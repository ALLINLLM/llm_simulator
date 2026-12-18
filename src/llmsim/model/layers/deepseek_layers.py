"""DeepSeek MLA/MoE 与 V4 稀疏注意力的 layer builders（注册到 _layer_registry）。

权重承载规范（R18，公式与旧 profile.count 逐项对齐，来源 git 8f58549）：
- mla: 5 个矩阵 + 4 个 norm（norm_pre h / q_norm ql / kv_norm kl / out_norm h）
- routed_experts: MoELayer w13/w2（active=topk 份额）+ shared（active=full）
- router: LinearLayer [ex, h]（仅 V3/V32；V4 router 均为 _KernelLayer 无权重，
  与旧 V4 count 无 router 项逐项一致）
- dense_ffn: 前缀 dense 层 gateup/down
- mtp: mtp_block 计算层承载公式 WeightSpec(params=mtp_each, active=0)
- v32 indexer / v4 attention/mhc/compressor: 计算层（LinearLayer/_KernelLayer）承载权重
"""
from collections import Counter

from ..metadata import resolve_component_dtype
from ..modelspec import ModelSpec
from ..registry import _layer_registry, register_layer
from .base_layer import (
    AttentionLayer, DecodeLayerSpec, LayerSpec, BaseLinearLayer, ReplicateLinearLayer, ColumnParallelLinearLayer, RowParallelLinearLayer, MixtureOfExpertsLayer,
    NormLayer, ParallelLmLayer, ParallelSpec, VocabEmbeddingLayer, WeightSpec,
    _KernelLayer, _stream, RopeLayer
)
from .sparse_layer import sparse_layer
from .compress_layer import compress_layer


def _wdt(meta, kind: str) -> str:
    """组件在无 layer_dtypes 时的默认 dtype（spec 4.1 的 quant.method 层）。"""
    q = meta.quant
    if kind in ("mla", "attention", "dense_ffn", "mlp", "routed_experts", "experts", "mtp"):
        return q.method
    return "bf16"


def _w(meta, name: str, dims, kind: str) -> WeightSpec:
    """自然张量形状权重：dtype 按 layer_dtypes > 默认（_wdt）解析，scale 随权重绑定。"""
    w = WeightSpec(name=name, dims=list(dims), kind=kind)
    w.dtype = resolve_component_dtype(meta, kind, _wdt(meta, kind))
    w.bind_scale(meta.quant)   # R25：scale 随 weight 管理
    return w


def _wformula(meta, name: str, params: int, kind: str) -> WeightSpec:
    """公式权重：单维 [params] 承载（无自然张量形状的组件项）。"""
    w = WeightSpec(name=name, dims=[params], kind=kind)
    w.dtype = resolve_component_dtype(meta, kind, _wdt(meta, kind))
    w.bind_scale(meta.quant)
    return w


def _suffix(li: int, expand: bool) -> str:
    return f"_l{li}" if expand else ""


# ---------------------------------------------------------------------------
# 旧公式（git 8f58549 profile.count，逐项对齐）
# ---------------------------------------------------------------------------
def _mla_params(meta) -> int:
    """mla_each = 5 矩阵和 + 2h + ql + kl（norm_pre h + q_norm ql + kv_norm kl
    + out_norm h）。"""
    h = meta.hidden_size
    ql = meta.q_lora_rank or 0
    kl = meta.kv_lora_rank or 0
    qn = meta.qk_nope_head_dim or 0
    qr = meta.qk_rope_head_dim or 0
    vd = meta.v_head_dim or 0
    nh = meta.num_attention_heads
    return (h * ql + ql * nh * (qn + qr)
            + h * (kl + qr) + kl * nh * (qn + vd)
            + h * nh * vd + 2 * h + ql + kl)


def _routed_total(meta) -> int:
    """routed_total = (ex+shared)*3*h*mi（不含 router）。"""
    h = meta.hidden_size
    mi = meta.moe_intermediate_size or meta.intermediate_size
    ex = meta.n_routed_experts or meta.num_experts or 0
    shared = meta.num_shared_experts or 0
    return (ex + shared) * 3 * h * mi


def _router_params(meta) -> int:
    """router = h*ex。"""
    h = meta.hidden_size
    ex = meta.n_routed_experts or meta.num_experts or 0
    return h * ex


def _attention_params(meta) -> int:
    """V4 attention_each = h*ql + ql*nl*hd + h*hd + (nl*hd//og)*(og*ol)
    + (og*ol)*h + ql + hd + nl。"""
    h = meta.hidden_size
    nl = meta.num_attention_heads
    hd = meta.head_dim
    ql = meta.q_lora_rank or 0
    og = meta.o_groups or 1
    ol = meta.o_lora_rank or 0
    return (h * ql + ql * nl * hd + h * hd
            + (nl * hd // og) * (og * ol) + (og * ol) * h
            + ql + hd + nl)


def _mhc_each(meta) -> int:
    """V4 mhc_each = (2+m)*m*(m*h) + (2+m)*m + 3。"""
    m = meta.hc_mult or 1
    h = meta.hidden_size
    return (2 + m) * m * (m * h) + (2 + m) * m + 3


def _compressor_params(meta, layer_type: str) -> int:
    """V4 compressor(lt)：csa 含 indexer 部分；hca 纯压缩；sliding 为 0。"""
    h, hd = meta.hidden_size, meta.head_dim
    if layer_type == "sliding_attention":
        return 0
    if layer_type == "compressed_sparse_attention":
        r = meta.compress_rates.get("compressed_sparse_attention", 4)
        coff = 2
        base = 2 * h * coff * hd + r * coff * hd + hd
        ni, ci = meta.index_n_heads or 0, meta.index_head_dim or 0
        indexer = ((meta.q_lora_rank or 0) * ni * ci + h * ni
                   + 2 * h * coff * ci + r * coff * ci + ci)
        return base + indexer
    r = meta.compress_rates.get("heavily_compressed_attention", 128)
    return 2 * h * hd + r * hd + hd


def _is_v4(meta) -> bool:
    """V4 家系判定（V4 / V4.1 共用稀疏注意力装配与公式）。"""
    return meta.arch_family in ("deepseek_v4", "deepseek_v41")


def _mtp_each(meta) -> int:
    """mtp_each：V3 = mla + routed_total + router + 2h² + 2h；V4 =
    attention_each + routed_total + 2h（active=0）。"""
    h = meta.hidden_size
    if _is_v4(meta):
        return _attention_params(meta) + _routed_total(meta) + 2 * h
    return (_mla_params(meta) + _routed_total(meta) + _router_params(meta)
            + h * 2 * h + 2 * h)


# ---------------------------------------------------------------------------
# V3/V32：MLA 层 builders
# ---------------------------------------------------------------------------
def _mla_attn_layers(meta, parallel, suffix, t, inp_pre, li, expand) -> list:
    """MLA 注意力段公共层：norm_pre + 5 矩阵（kind="mla"）+ attn + o_proj
    + residual。V32 时给 attn_mla 附 index_topk（Task 10 infer-in-class 消费）。"""
    h = meta.hidden_size
    ql = meta.q_lora_rank or 0
    kl = meta.kv_lora_rank or 0
    qn, qr, vd = (meta.qk_nope_head_dim or 0, meta.qk_rope_head_dim or 0,
                  meta.v_head_dim or 0)
    nh = meta.num_attention_heads
    mpe = meta.max_position_embeddings
    extra = ({"index_topk": meta.index_topk}
             if getattr(meta, "index_topk", None) else {})
    
    if li == 0:
        prenorm_layer = NormLayer(f"norm_pre{suffix}", [inp_pre[0]], [t("x_pre")], hidden=h,
                          wkind="mla")
    else:
        prenorm_layer = NormLayer(f"norm_pre{suffix}", [inp_pre[0], inp_pre[1]], [t("x_pre"), t("x_pre_residual")], hidden=h,
                                  wkind="mla")
    
    pre_attn_layers = [
        prenorm_layer,
        ReplicateLinearLayer(f"mla_q_a{suffix}", [t("x_pre")], [t("q_latent")],
                    op_type="mla_q_a",
                    weight=_w(meta, f"w_q_a{suffix}", [ql, h], "mla"),
                    parallel=None, attrs_extra={}),
        NormLayer(f"norm_q{suffix}", [t("q_latent")], [t("q_latent_norm")], hidden=ql,
                          wkind="mla"),
        ColumnParallelLinearLayer(f"mla_q_b{suffix}", [t("q_latent_norm")], [t("q")],
                    op_type="mla_q_b",
                    weight=_w(meta, f"w_q_b{suffix}", [nh * (qn + qr), ql], "mla"),
                    parallel=parallel,
                    attrs_extra={"nope": qn, "rope": qr}),
        
        # q nope rope split
        _KernelLayer(f"q_split{suffix}", "split",
                        [t("q")], [t("qn"), t("qr")],
                        attrs={"axis":-1, "split_ratio":[qn/qr, 1]}),
        
        # KV 投影到单 latent（kl+qr）：缓存从逐头 MHA KV 降为 MQA latent，
        # 这是 MLA 省显存的核心；latent 全卡一致故不切分（tp=None）
        ReplicateLinearLayer(f"mla_kv_a{suffix}", [t("x_pre")], [t("kv_latent")],
                    op_type="mla_kv_a",
                    weight=_w(meta, f"w_kv_a{suffix}", [kl + qr, h], "mla"),
                    parallel=None, attrs_extra={"dim": kl + qr, "tp": None}),
        
        # kv nope rope split
        _KernelLayer(f"mla_kv_a_split{suffix}", "split",
                        [t("kv_latent")], [t("kv_latent_nope"), t("kv_latent_rope")],
                        attrs={"axis":-1, "split_ratio":[kl/qr, 1]}),
        NormLayer(f"norm_kv_nope{suffix}", [t("kv_latent_nope")], [t("kv_latent_nope_norm")], hidden=kl,
                                  wkind="mla"),
        # rope
        RopeLayer(f"rotary{suffix}" if expand else "layer0_rotary",
                [inp_pre[-1], t("qr"), t("kv_latent_rope")], [t("qr_o"), t("kv_latent_rope_o")],
                head_dim=meta.head_dim, max_position_embeddings=mpe, rotary_dim=qr),
        
        # absorb k：权重吸收（weight absorption）——q_nope 先乘 W_UK^T
        # （[nh, kl, qn] bmm），使注意力只需对 kl 维 latent 做 QK，
        # KV 缓存保持单 latent 而非展开后的逐头 K
        _KernelLayer(f"reshape_qn{suffix}", "reshape",
                                [t("qn")], [t("qn_4d")],
                                attrs={"axis":[[2]], "shapes":[[-1, qn]]}),
        _KernelLayer(f"transpose_qn{suffix}", "transpose",
                                        [t("qn_4d")], [t("qn_4dt")],
                                        attrs={"permute":[2,0,1,3]}),
        
        ColumnParallelLinearLayer(f"absorb_k{suffix}", [t("qn_4dt")], [t("qn_absorbk")],
                        op_type="bmm",
                        weight=_w(meta, f"w_qn_absorbk{suffix}", [nh, kl, qn], "mla"),
                        parallel=parallel, attrs_extra={"dim": nh, "tp": None}),
        _KernelLayer(f"post_transpose_q{suffix}", "transpose",
                                                [t("qn_absorbk")], [t("qn_absorbkt")],
                                                attrs={"permute":[1,2,0,3]}),
        _KernelLayer(f"post_reshape_q{suffix}", "reshape",
                                        [t("qn_absorbkt")], [t("qn_3d")],
                                        attrs={"axis":[[2,3]], "shapes":[[-1]]}),
        _KernelLayer(f"post_concat_q{suffix}", "concat",
                                                [t("qn_3d"), t("qr_o")], [t("q_3d")],
                                                attrs={"axis":[2]}),
        _KernelLayer(f"post_concat_k{suffix}", "concat",
                                [t("kv_latent_nope_norm"), t("kv_latent_rope_o")],[t("kv_latent_k")], 
                                attrs={"axis":[2]}),
    ]
    indexer_layers, out_post = [], []
    if meta.arch_family == "deepseek_v32":
        indexer_in_pre = [t("q_latent_norm"), t("x_pre"), inp_pre[-1]]
        indexer_layers, out_post = _v32_indexer_layer(meta, suffix, t, indexer_in_pre)

    post_attn_layers = [
        AttentionLayer(f"attn_mla{suffix}", [t("q_3d"), t("kv_latent_k"), t("kv_latent_nope_norm")]+out_post, [t("ctx")],
                       impl= "sparse_attn" if meta.arch_family == "deepseek_v32" else "mla", num_heads=nh,
                       num_kv_heads=1, head_dim=qn + qr,
                       parallel=parallel,
                       **extra),
        _KernelLayer(f"reshape_attn{suffix}", "reshape",
                        [t("ctx")], [t("ctx_4d")],
                        attrs={"axis":[[2]], "shapes":[[-1, kl]]}),
        _KernelLayer(f"transpose_attn{suffix}", "transpose",
                        [t("ctx_4d")], [t("ctx_4dt")],
                        attrs={"permute":[2,0,1,3]}),
        # absorb v：对称地吸收 W_UV（[nh, vd, kl] bmm），把 kl 维上下文
        # 映回 vd 维头输出，避免缓存展开后的 V
        ColumnParallelLinearLayer(f"absorb_v{suffix}", [t("ctx_4dt")], [t("ctx_absorbv")],
                        op_type="bmm",
                        weight=_w(meta, f"w_qn_absorbv{suffix}", [nh, vd, kl], "mla"),
                        parallel=parallel, attrs_extra={"dim": nh, "tp": None}),
        _KernelLayer(f"post_transpose_attn{suffix}", "transpose",
                                                [t("ctx_absorbv")], [t("ctx_absorbvt")],
                                                attrs={"permute":[1,2,0,3]}),
        _KernelLayer(f"post_reshape_attn{suffix}", "reshape",
                                        [t("ctx_absorbvt")], [t("ctx_3d")],
                                        attrs={"axis":[[2,3]], "shapes":[[-1]]}),
        RowParallelLinearLayer(f"mla_o_proj{suffix}", [t("ctx_3d")], [t("attn_out")],
                    op_type="mla_o_proj",
                    weight=_w(meta, f"w_o{suffix}", [h, nh * vd], "mla"),
                    parallel=parallel,
                    attrs_extra={"dim": h, "tp": "row"}),
        NormLayer(f"norm_post{suffix}", [t("attn_out"), t("x_pre") if li == 0 else t("x_pre_residual")], [t("x_post"), t("y_attn_residual")], hidden=h,
                                  wkind="mla")
    ]
    return pre_attn_layers + indexer_layers + post_attn_layers


def _v32_indexer_layer(meta, suffix, t, in_pre):
    """V32 indexer：idx_q [ni*ci, ql] + idx_k [ni, h] + idx_s [2h*ci + 5ci]。"""
    ql = meta.q_lora_rank or 0
    h = meta.hidden_size
    ni = meta.index_n_heads or 0
    ci = meta.index_head_dim or 0
    qr = meta.qk_rope_head_dim or 0
    mpe = meta.max_position_embeddings
    
    indexer_layers = [
            ReplicateLinearLayer(f"indexer_qr_{suffix}", [in_pre[0]], [t("indexer_qr")],
                        op_type="matmul",
                        weight=_w(meta, f"indexer_qr.weight{suffix}", [ni*ci, ql], "indexer"),
                        parallel=None, attrs_extra={}),
            ReplicateLinearLayer(f"indexer_hidden_state_{suffix}", [in_pre[1]], [t("indexer_hidden_state")],
                                    op_type="matmul",
                                    weight=_w(meta, f"indexer_hinden_state.weight{suffix}", [ni+ci, h], "indexer"),
                                    parallel=None, attrs_extra={}),
            _KernelLayer(f"indexer_qr_split{suffix}", "split",
                                    [t("indexer_qr")], [t("indexer_qr_nope"), t("indexer_qr_rope")],
                                    attrs={"axis":-1, "split_ratio":[ci/qr - 1, 1]}),
            _KernelLayer(f"indexer_hidden_state_split{suffix}", "split",
                                                [t("indexer_hidden_state")], [t("indexer_hidden_state_weight"), t("indexer_hidden_state_nrope")],
                                                attrs={"axis":-1, "split_ratio":[ni/ci, 1]}),
            NormLayer(f"indexer_norm_pre{suffix}", [t("indexer_hidden_state_nrope")], [t("indexer_hidden_state_post_nrope")], hidden=ci,
                          wkind="mla"),
            _KernelLayer(f"indexer_hidden_state_nrope_split{suffix}", "split",
                                                            [t("indexer_hidden_state_post_nrope")], [t("indexer_hidden_state_post_nope"), t("indexer_hidden_state_post_rope")],
                                                            attrs={"axis":-1, "split_ratio":[ci/qr - 1, 1]}),
            # rope
            RopeLayer(f"indexer_rotary{suffix}",
                    [in_pre[-1], t("indexer_qr_rope"), t("indexer_hidden_state_post_rope")], [t("indexer_qr_rope_o"), t("indexer_hidden_state_post_rope_o")],
                    head_dim=ci, max_position_embeddings=mpe, rotary_dim=qr),
            _KernelLayer(f"indexer_concat_qr{suffix}", "concat",
                                                            [t("indexer_qr_nope"), t("indexer_qr_rope_o")], [t("indexer_qr_nope_merge")],
                                                            attrs={"axis":[2]}),
            _KernelLayer(f"indexer_concat_hidden_state{suffix}", "concat",
                                    [t("indexer_hidden_state_post_nope"), t("indexer_hidden_state_post_rope_o")],[t("indexer_hidden_state_post_nope_merge")], 
                                    attrs={"axis":[2]})
    ]
    sparse_attn_in_pre = [t("indexer_qr_nope_merge"), t("indexer_hidden_state_post_nope_merge"), t("indexer_hidden_state_weight")]
    sparse_attn_layers, out_post = sparse_layer(meta, suffix, t, sparse_attn_in_pre)
    return indexer_layers + sparse_attn_layers, out_post


def _v4_indexer_layer(meta, suffix, t, in_pre, indexer_attrs):
    """V4 indexer：idx_q [ni*ci, ql] + idx_k [ni, h] + idx_s [2h*ci + 5ci]。"""
    ql = meta.q_lora_rank or 0
    h = meta.hidden_size
    ni = meta.index_n_heads or 0
    ci = meta.index_head_dim or 0
    qr = meta.qk_rope_head_dim or 0
    mpe = meta.max_position_embeddings
    r = int((indexer_attrs or {}).get("ratio") or 4)
    
    indexer_layers = [
            ReplicateLinearLayer(f"indexer_qr_{suffix}", [in_pre[0]], [t("indexer_qr")],
                        op_type="matmul",
                        weight=_w(meta, f"indexer_qr.weight{suffix}", [ni*ci, ql], "indexer"),
                        parallel=None, attrs_extra={}),
    
            _KernelLayer(f"indexer_qr_split{suffix}", "split",
                                    [t("indexer_qr")], [t("indexer_qr_nope"), t("indexer_qr_rope")],
                                    attrs={"axis":-1, "split_ratio":[ci/qr - 1, 1]}),
            # rope
            RopeLayer(f"indexer_rotary{suffix}",
                    [in_pre[-1], t("indexer_qr_rope")], [t("indexer_qr_rope_o")],
                    head_dim=ci, max_position_embeddings=mpe, rotary_dim=qr),
            _KernelLayer(f"indexer_concat_qr{suffix}", "concat",
                                                            [t("indexer_qr_nope"), t("indexer_qr_rope_o")], [t("indexer_qr_nope_merge")],
                                                            attrs={"axis":[2]}),
    ]
    compress_layers_in_pre = [in_pre[1]]
    compress_layers, compress_layers_outputs = compress_layer(
            meta, suffix, t, compress_layers_in_pre, compressor_type="compressor_csa",
            ratio=r, ns="idx_")
    sparse_attn_in_pre = [t("indexer_qr_nope_merge"), compress_layers_outputs[0], in_pre[-2]]
    sparse_attn_layers, out_post = sparse_layer(meta, suffix, t, sparse_attn_in_pre, indexer_attrs)
    return indexer_layers + compress_layers + sparse_attn_layers, out_post


@register_layer("mla_moe")
def _mla_moe_decode_layer(meta, parallel, li, expand, inp=None):
    """V3/V32 稀疏层：MLA + router（LinearLayer，[ex, h]）+ MoE（w13/w2/shared
    active=topk 份额）+ mla_norms（+ V32 indexer）。"""
    h = meta.hidden_size
    mi = meta.moe_intermediate_size or meta.intermediate_size
    ex = meta.n_routed_experts or meta.num_experts or 0
    topk = meta.num_experts_per_tok or 1
    suffix = _suffix(li, expand)
    t = (lambda name: f"{name}{suffix}")
    if inp is None:
        inp = ["x_embed" if li == 0 else _stream("y_mlp", li - 1, expand), "x_pos"]
    layers = _mla_attn_layers(meta, parallel, suffix, t, inp, li, expand)
    layers += [
        ReplicateLinearLayer(f"moe_router{suffix}", [t("x_post")], [t("routing")],
                    op_type="moe_router",
                    weight=_w(meta, f"router{suffix}", [ex, h], "router"),
                    attrs_extra={"num_experts": ex, "num_experts_per_tok": topk}),
        MixtureOfExpertsLayer(f"moe_experts{suffix}",
                              [t("x_post"), t("routing")], [t("y_mlp")],
                              num_experts=ex,
                              num_experts_per_tok=topk,
                              shared_experts=meta.num_shared_experts or 0,
                              intermediate=mi, hidden_size=h,
                              weight=_w(meta, f"w_moe{suffix}", [1], "routed_experts"),
                              parallel=parallel,
                              fused=True, quant=meta.quant),
    ]
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0_moe", depth=li,
                         layer_type="mla_moe", num_layers=1)
    for layer in layers:
        dl.add(layer)
    layer_outputs = [t("y_mlp"), t("y_attn_residual")]
    return dl, layer_outputs


@register_layer("mla_dense")
def _mla_dense_decode_layer(meta, parallel, li, expand, inp=None):
    """V3/V32 前缀 dense 层：MLA + gateup/silu/down（kind="dense_ffn"）
    + mla_norms（+ V32 indexer）。折叠时后缀 _dense 与 mla_moe 区分。"""
    h = meta.hidden_size
    inter = meta.intermediate_size
    suffix = f"_l{li}" if expand else ""
    t = (lambda name: f"{name}{suffix}")
    if inp is None:
        inp = ["x_embed" if li == 0 else _stream("y_mlp", li - 1, expand), "x_pos"]
    layers = _mla_attn_layers(meta, parallel, suffix, t, inp, li, expand)
    layers += [
        ColumnParallelLinearLayer(f"gateup{suffix}", [t("x_post")], [t("gateup_out")],
                    op_type="gateup_proj",
                    weight=_w(meta, f"w_gateup{suffix}", [2 * inter, h], "dense_ffn"),
                    parallel=parallel),
        _KernelLayer(f"activation{suffix}", "silu_mul",
                     [t("gateup_out")], [t("act")], attrs={}),
        RowParallelLinearLayer(f"down{suffix}", [t("act")], [t("y_mlp")],
                    op_type="down_proj",
                    weight=_w(meta, f"w_down{suffix}", [h, inter], "dense_ffn"),
                    parallel=parallel),
    ]
    
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0_dense", depth=li,
                         layer_type="mla_dense", num_layers=1)
    for layer in layers:
        dl.add(layer)
    layer_outputs = [t("y_mlp"), t("y_attn_residual")]
    return dl, layer_outputs


# ---------------------------------------------------------------------------
# V4：稀疏注意力层 builder（sliding / csa / hca）
# ---------------------------------------------------------------------------
def _v4_schedules(meta):
    """V4 层调度（与 V4Profile._schedules 同源，供 registry builder 使用）。"""
    L = meta.num_hidden_layers
    layers = list(meta.layer_types)
    if not layers:
        layers = ["sliding_attention"] * min(2, L)
        while len(layers) < L:
            layers.append("compressed_sparse_attention")
            if len(layers) < L:
                layers.append("heavily_compressed_attention")
        layers = layers[:L]
    mlp = list(meta.mlp_layer_types)
    if not mlp:
        mlp = ["hash_moe"] * min(3, L) + ["moe"] * max(0, L - 3)
    return layers, mlp


@register_layer("v4_moe")
def _v4_decode_layer(meta, parallel, li, expand, current_layers, inp=None):
    """V4 层：lt/mlp_type/输入流由调度推导（li 为实际层下标；折叠时为该
    layer_type 首次出现下标）。"""
    layers, mlps = _v4_schedules(meta)
    lt = layers[li]
    mlp_type = mlps[li] if li < len(mlps) else "moe"
    return _v4_layer(meta, parallel, current_layers, expand, lt, mlp_type, inp)


def _v4_layer(meta, parallel, li, expand, lt, mlp_type, inp_stream) -> DecodeLayerSpec:
    """V4 单层装配：mhc 前后处理 + qkv latent（ql+hd 联合投影）+ SWA topk
    （sliding）/ indexer+compressor（csa/hca）+ o_groups 分组 o_proj（低秩 ol）
    + MoE（hash_moe/moe）。"""
    h = meta.hidden_size
    hd = meta.head_dim
    mi = meta.moe_intermediate_size or meta.intermediate_size
    ex = meta.n_routed_experts or meta.num_experts or 0
    topk = meta.num_experts_per_tok or 1
    nh = meta.num_attention_heads
    nkv = meta.num_key_value_heads
    # mhc（head compression）通道数：2+m 个通道 × 每通道维 m*h；
    # mhc_pre/post 与 hc_head 共享该形状（fn/scale/base 三件 float32 张量）
    mix_hc = (2 + meta.hc_mult) * meta.hc_mult
    hc_dim = meta.hc_mult * h
    ql = meta.q_lora_rank or 0
    qr = meta.qk_rope_head_dim or 0
    mpe = meta.max_position_embeddings
    suffix = f"_l{li}" if expand else f"_{lt}"
    t = (lambda name: f"{name}{suffix}")
    
    pre_layers = [
        _KernelLayer(f"mhc_pre{suffix}", "mhc_pre", [inp_stream[0]], [t("x_mhc_post_min"), t("x_mhc_comb_min"), t("x_mhc_input")],
                                weight=[
                                    WeightSpec(f"pre_mhc_pre{suffix}.fn", [mix_hc, hc_dim], kind="mhc", dtype="float32"),
                                    WeightSpec(f"pre_mhc_pre{suffix}.scale", [mix_hc,], kind="mhc", dtype="float32"),
                                    WeightSpec(f"pre_mhc_pre{suffix}.base", [mix_hc,], kind="mhc", dtype="float32"),
                                ],
                                parallel=None,
                                attrs={"hc_mult": meta.hc_mult, "hidden_size": h}),
        NormLayer(f"mhc_norm_pre{suffix}", [t("x_mhc_input")], [t("x_mhc_input_norm")], hidden=h,
                                  wkind="mla"),
        ReplicateLinearLayer(f"mla_qkv_{suffix}", [t("x_mhc_input_norm")], [t("mla_qkv")],
                            op_type="matmul",
                            weight=_w(meta, f"mla_qkv_{suffix}.weight", [ql+hd, h], "mla"),
                            parallel=None, attrs_extra={}),
        NormLayer(f"mla_qkv_norm_{suffix}", [t("mla_qkv")], [t("mla_qkv_norm")], hidden=ql+hd,
                                          wkind="mla"),
        
        # split int q, kvn, kvr
        _KernelLayer(f"q_split{suffix}", "split",
                        [t("mla_qkv_norm")], [t("mla_q"), t("mla_kvn"), t("mla_kvr")],
                        attrs={"axis":-1, "split_ratio":[ql/qr, hd/qr-1, 1]}),
        ColumnParallelLinearLayer(f"mla_q_{suffix}", [t("mla_q")], [t("mla_q_mh")],
                        op_type="matmul",
                        weight=_w(meta, f"mla_q_{suffix}.weight", [nh*hd, ql], "mla"),
                        parallel=parallel, attrs_extra={}),
    ]
    
    swa_kv_preprocess_layers = [
        # q norm
        NormLayer(f"mla_q_norm{suffix}", [t("mla_q_mh")], [t("mla_q_mh_norm")], hidden=0,
                                                  wkind="mla"),
        # split int q, kvn, kvr
        _KernelLayer(f"mla_q_norm_split{suffix}", "split",
                        [t("mla_q_mh_norm")], [t("mla_q_mh_normn"), t("mla_q_mh_normr")],
                        attrs={"axis":-1, "split_ratio":[hd/qr-1, 1]}),
        # rope
        RopeLayer(f"mla_swa_rotary{suffix}",
                    [inp_stream[-1], t("mla_q_mh_normr"), t("mla_kvr")], [t("mla_q_mh_normr_o"), t("mla_kvr_o")],
                    head_dim=meta.head_dim, max_position_embeddings=mpe, rotary_dim=qr),
        _KernelLayer(f"concat_q{suffix}", "concat",
                        [t("mla_q_mh_normn"), t("mla_q_mh_normr")], [t("q_3d")],
                        attrs={"axis":[2]}),
        _KernelLayer(f"swa_concat_k{suffix}", "concat",
                        [t("mla_kvn"), t("mla_kvr_o")],[t("swa_k")], 
                        attrs={"axis":[2]}),
        _KernelLayer(f"swa_concat_k{suffix}", "concat",
                                [t("mla_kvn"), t("mla_kvr_o")],[t("swa_k")], 
                                attrs={"axis":[2]}),
        _KernelLayer(f"compute_swa_indice{suffix}", "topk",
                                                 [t("swa_k")], [t("swa_k_value"), t("swa_k_indice")], 
                                                 attrs={"topk":meta.sliding_window})
                
    ]
    r = 1
    indexer_layers, indexer_out_post = [], []
    compress_layers, compress_layers_outputs = [], []
    attn_op_type = ""
    if lt != "sliding_attention":
        r = meta.compress_rates.get(lt,
                                    4 if lt == "compressed_sparse_attention" else 128)
        attn_op_type = ("compressor_csa" if lt == "compressed_sparse_attention"
                   else "compressor_hca")
        coff = 2 if attn_op_type == "compressor_csa" else 1
        
        if attn_op_type == "compressor_csa":
            ni = meta.index_n_heads or 0
            pre_indexer_layers = [
                ReplicateLinearLayer(f"indexer_score_{suffix}", [t("x_mhc_input_norm")], [t("indexer_score")],
                            op_type="matmul",
                            weight=_w(meta, f"indexer_score_{suffix}.weight", [ni*2*coff, h], "indexer"),
                            parallel=None, attrs_extra={}),
                ReplicateLinearLayer(f"indexer_weight_{suffix}", [t("x_mhc_input_norm")], [t("indexer_weight")],
                            op_type="matmul",
                            weight=_w(meta, f"indexer_weight_{suffix}.weight", [ni, h], "indexer"),
                            parallel=None, attrs_extra={}),
                        
            ]
            indexer_in_pre = [t("mla_q"), t("indexer_score"), t("indexer_weight"), inp_stream[-1]]
            kv_types = {1:"ratio"}
            indexer_attrs={'ratio':r, "kv_types":kv_types}
            indexer_layers, indexer_out_post = _v4_indexer_layer(meta, suffix, t, indexer_in_pre, indexer_attrs)
            indexer_layers = pre_indexer_layers+indexer_layers

        pre_compress_layers = [
            ReplicateLinearLayer(f"compress_score_{suffix}", [t("x_mhc_input_norm")], [t("compress_score")],
                        op_type="matmul",
                        weight=_w(meta, f"compress_score_{suffix}.weight", [2*coff*hd, h], attn_op_type),
                        parallel=None, attrs_extra={})
        ]
        compress_layers_in_pre = [t("compress_score")]
        compress_layers, compress_layers_outputs = compress_layer(
            meta, suffix, t, compress_layers_in_pre, compressor_type=attn_op_type,
            ratio=r)
        compress_layers = pre_compress_layers+compress_layers
        
    attn_layers = []
    group = meta.o_groups or 1
    local_group = group/parallel.tp_size
    ol= meta.o_lora_rank or 0
    kv_types = {1:"window",2:"window", 5:"ratio",6:"ratio"} if compress_layers_outputs else {1:"window",2:"window"}
    mla_attrs={'num_heads':nh, "num_kv_heads": nkv, 'window':meta.sliding_window,'ratio':r, "kv_types":kv_types}
    if attn_op_type == "compressor_csa":
        mla_attrs["index_topk"] = meta.index_topk
        
    attn_layers = [
        AttentionLayer(f"sparse_attn{suffix}", 
                       [t("q_3d"), t("swa_k"), t("swa_k"), t("swa_k_value"), t("swa_k_indice")] + compress_layers_outputs + indexer_out_post, 
                       [t("ctx")],
                        impl="sparse_attn", head_dim=hd,
                        parallel=parallel,
                        **mla_attrs),
        _KernelLayer(f"reshape_ctx{suffix}", "reshape",
                                        [t("ctx")], [t("ctx_reshape")],
                                        attrs={"axis":[[2]], "shapes":[[local_group, -1]]}),
        _KernelLayer(f"transpose_ctx_reshape{suffix}", "transpose",
                                                [t("ctx_reshape")], [t("ctx_reshapet")],
                                                attrs={"permute":[2,0,1,3]}),
        # 分组输出投影：ctx 先按 o_groups 分组 reshape，组内 bmm 降到低秩 ol，
        # 再经 o_proj（[h, group*ol]）回 hidden；TP 时组数按 tp_size 折减
        ReplicateLinearLayer(f"grouped_o_a{suffix}", [t("ctx_reshapet")], [t("o_latent")],
                            op_type="bmm", 
                            weight=_w(meta, f"grouped_o_a{suffix}.weight", [local_group, ol, (nh/parallel.tp_size)*hd//local_group], "attention"),
                            parallel=parallel,
                            attrs_extra={}),
        _KernelLayer(f"transpose_grouped_o_a{suffix}", "transpose",
                                                        [t("o_latent")], [t("o_latentt")],
                                                        attrs={"permute":[1,2,0,3]}),
        _KernelLayer(f"transpose_grouped_o_a_reshape{suffix}", "reshape",
                                                [t("o_latentt")], [t("o_latentt_reshape")],
                                                attrs={"axis":[[2,3]], "shapes":[[-1]]}),
        RowParallelLinearLayer(f"o_proj{suffix}", [t("o_latentt_reshape")], [t("attn_out")],
                    op_type="matmul", 
                    weight=_w(meta, f"o_proj{suffix}.weight", [h, group*ol], "attention"),
                    parallel=parallel,
                    attrs_extra={"hidden": h}), 
    ]
    
    post_layers = [
        _KernelLayer(f"post_mhc_post{suffix}", "mhc_post", [t("attn_out"), inp_stream[0], t("x_mhc_post_min"), t("x_mhc_comb_min")], [t("post_residual_mhc")],
                                        parallel=None,
                                        attrs={"hc_mult": meta.hc_mult, "hidden_size": h}),
        _KernelLayer(f"post_mhc_pre{suffix}", "mhc_pre", [t("post_residual_mhc")], [t("post_x_mhc_post_min"), t("post_x_mhc_comb_min"), t("post_x_mhc_input")],
                                weight=[
                                    WeightSpec(f"post_mhc_pre{suffix}.fn", [mix_hc, hc_dim], kind="mhc", dtype="float32"),
                                    WeightSpec(f"post_mhc_pre{suffix}.scale", [mix_hc,], kind="mhc", dtype="float32"),
                                    WeightSpec(f"post_mhc_pre{suffix}.base", [mix_hc,], kind="mhc", dtype="float32"),
                                ],
                                parallel=None,
                                attrs={"hc_mult": meta.hc_mult, "hidden_size": h}),
        NormLayer(f"mhc_norm_post{suffix}", [t("post_x_mhc_input"), ], [t("y_hc")], hidden=h,
                                    wkind="mla"),
    ]
    
    moe_layer = [
        ReplicateLinearLayer(f"moe_router{suffix}", [t("y_hc")], [t("routing")],
                            op_type="moe_router",
                            weight=_w(meta, f"router{suffix}", [ex, h], "router"),
                            attrs_extra={"num_experts": ex, "num_experts_per_tok": topk}),
        MixtureOfExpertsLayer(f"moe_experts{suffix}", [t("y_hc"), t("routing")],
                              [t("y_mlp")],
                              num_experts=ex,
                              num_experts_per_tok=topk,
                              shared_experts=meta.num_shared_experts or 0,
                              intermediate=mi, hidden_size=h,
                              weight=_w(meta, f"w_moe{suffix}", [1], "routed_experts"),
                              parallel=parallel,
                              fused=True, quant=meta.quant, mlp_type=mlp_type, vocab_size=meta.vocab_size)
    ]
    post_moe_mhc = [
        _KernelLayer(f"post_mlp_mhc_post{suffix}", "mhc_post", [t("y_mlp"), t("post_residual_mhc"), t("post_x_mhc_post_min"), t("post_x_mhc_comb_min")], [t("mlp_post_residual_mhc")],
                                            parallel=None,
                                            attrs={"hc_mult": meta.hc_mult, "hidden_size": h}),
    ]
    layers = pre_layers + swa_kv_preprocess_layers + indexer_layers + compress_layers + attn_layers + post_layers + moe_layer + post_moe_mhc
    outputs_layers = [t("mlp_post_residual_mhc")]
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else f"layer0_{lt}", depth=li,
                         layer_type=lt, num_layers=1)
    for layer in layers:
        dl.add(layer)
    return dl, outputs_layers


# ---------------------------------------------------------------------------
# ModelSpec 组装
# ---------------------------------------------------------------------------
def _mtp_spec(meta, tail) -> DecodeLayerSpec:
    """MTP 预测块（R21：权重挂计算层）——mtp_block 算子消费尾流、承载
    公式 WeightSpec（active=0，不参与单 token 激活路径）。"""
    w = _wformula(meta, "mtp", _mtp_each(meta), "mtp")
    w.active_params = 0
    dl = DecodeLayerSpec(name="mtp", depth=meta.num_hidden_layers,
                         layer_type="mtp", num_layers=meta.num_nextn_predict_layers)
    mtp_in = tail[0] if isinstance(tail, (list, tuple)) else tail
    dl.add(_KernelLayer("mtp_block", "mtp_block", [mtp_in], ["mtp_out"],
                        weight=[w], attrs={"op_type": "mtp_block"}))
    return dl


def _add_v3_layers(ms, meta, parallel, expand, inp_pre=["x_embed", "x_pos"]) -> str:
    """V3/V32：mla_dense × n_dense + mla_moe × n_sparse（折叠两 spec /
    展开逐层）；返回尾流名。"""
    L = meta.num_hidden_layers
    n_dense = min(meta.first_k_dense_replace or 0, L)
    build_dense = _layer_registry.builder("mla_dense")
    build_moe = _layer_registry.builder("mla_moe")
    tail = inp_pre
    if expand:
        for li in range(L):
            builder = build_dense if li < n_dense else build_moe
            dl, layer_outputs = builder(meta, parallel, li, True, inp=tail)
            ms.add_decode_layer(dl)
            tail = layer_outputs + [inp_pre[-1]]
        return tail[:-1]
    
    if n_dense:
        dl, layer_outputs = build_dense(meta, parallel, 0, True, inp=tail)
        dl.num_layers = n_dense
        ms.add_decode_layer(dl)
        tail = layer_outputs + [inp_pre[-1]]
    if L - n_dense:
        dl, layer_outputs = build_moe(meta, parallel, 1, True, inp=tail)
        dl.num_layers = L - n_dense
        ms.add_decode_layer(dl)
        tail = layer_outputs + [inp_pre[-1]]
    return tail[:-1]


def _add_v4_layers(ms, meta, parallel, expand, inp_pre) -> str:
    """V4：Counter(layer_types) 折叠（每 lt 一个 spec）/ 逐层（展开）。"""
    layers, _ = _v4_schedules(meta)
    build = _layer_registry.builder("v4_moe")
    tail = inp_pre
    if expand:
        for li in range(len(layers)):
            dl, layer_outputs = build(meta, parallel, li, True, li, inp=tail)
            ms.add_decode_layer(dl)
            tail = layer_outputs + tail[-1:]
        return tail[:-1]
    counts = Counter(layers)
    seen = set()
    for li, lt in enumerate(layers):
        if lt in seen:
            continue
        current_layers = len(seen)
        dl, layer_outputs = build(meta, parallel, li, False, current_layers, inp=tail)
        dl.num_layers = counts[lt]
        ms.add_decode_layer(dl)
        tail = layer_outputs + tail[-1:]
        seen.add(lt)
    return tail[:-1]


def build_deepseek_spec(meta, framework_config: "FrameworkConfig", expand: bool,
                        profile=None) -> ModelSpec:
    """DeepSeek 全家族 ModelSpec 组装（R18：spec 权重承载与旧 profile.count
    逐项对齐；家族判定用 meta.arch_family）。"""
    h = meta.hidden_size
    ms = ModelSpec(id=meta.architecture or "", architecture=meta.architecture or "",
                   config_path=meta.config_path or "")
    ms.add_embed(VocabEmbeddingLayer(
        "embed", ["input_ids"], ["x_embed"],
        weight=_w(meta, "embed.weight", [meta.vocab_size, h], "embed"),
        parallel=framework_config.parallel))
    if _is_v4(meta):
        # V4 头压缩体系：embed 后 unsqueeze+expand 出 hc 通道维进入 decode，
        # 尾流经 hc_collapse（hc_head）折叠回 h 再接最终 norm/lm_head
        ms.add_embed(_KernelLayer(f"embed_hc_unsqueeze", "unsqueeze",
                             ["x_embed"], ["x_embed_unsqueeze"],
                             attrs={"axis":[-2]}))
        ms.add_embed(_KernelLayer(f"embed_hc_expand", "expand",
                                ["x_embed_unsqueeze"], ["x_embed_unsqueeze_expand"],
                                attrs={"op_type": "hc_expand", "axis":[-2],
                                       "values": [meta.hc_mult or 1]}))
        inp_pre=["x_embed_unsqueeze_expand", "x_pos"]
        tail = _add_v4_layers(ms, meta, framework_config.parallel, expand, inp_pre)
        decode_tail = tail
        mix_hc = (2 + meta.hc_mult) * meta.hc_mult
        hc_dim = meta.hc_mult * h
        ms.add_lm_head(_KernelLayer(f"hc_collapse", "hc_head",
                                        tail, ["hc_head_output"],
                                        weight=[
                                            WeightSpec(f"hc_head_op.fn", [mix_hc, hc_dim], kind="mhc", dtype="float32"),
                                            WeightSpec(f"hc_head_op.scale", [mix_hc,], kind="mhc", dtype="float32"),
                                            WeightSpec(f"hc_head_op.base", [mix_hc,], kind="mhc", dtype="float32"),
                                        ],
                                        parallel=None,
                                        attrs={"op_type": "hc_collapse",
                                               "hc_mult": meta.hc_mult, "hidden_size": h}))
        tail = ["hc_head_output"]
    else:
        inp_pre=["x_embed", "x_pos"]
        tail = _add_v3_layers(ms, meta, framework_config.parallel, expand, inp_pre)
        decode_tail = tail
    if meta.num_nextn_predict_layers:
        # mtp 位于 decode 段（先于 lm_head 算子），消费 decode 尾流
        ms.add_decode_layer(_mtp_spec(meta, decode_tail))
    tail_lm = [
        NormLayer("norm_final", tail, ["y_n", "y_n_residual"], hidden=h, wkind="norm_final"),
        ParallelLmLayer("lm_head", ["y_n"], ["logits"],
                        weight=_w(meta, "lm_head.weight", [meta.vocab_size, h], "lm_head"),
                        parallel=framework_config.parallel),
        LayerSpec("softmax", ["logits"], ["probs"], kernel="softmax"),
    ]
    ms.add_lm_head(tail_lm)
    return ms
