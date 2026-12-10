"""DeepSeek MLA/MoE 与 V4 稀疏注意力的 layer builders（注册到 _layer_registry）。

权重承载规范（R18，公式与旧 profile.count 逐项对齐，来源 git 8f58549）：
- mla: 5 个矩阵 + 4 个 norm（norm_pre h / q_norm ql / kv_norm kl / out_norm h）
- routed_experts: MoELayer w13/w2（active=topk 份额）+ shared（active=full）
- router: LinearLayer [ex, h]（仅 V3/V32；V4 router 均为 _KernelLayer 无权重，
  与旧 V4 count 无 router 项逐项一致）
- dense_ffn: 前缀 dense 层 gateup/down
- mtp: _WeightsOnlyLayer 单 WeightSpec(params=mtp_each, active=0)
- v32 indexer / v4 attention/mhc/compressor: _WeightsOnlyLayer 公式 WeightSpec
"""
from collections import Counter

from ..metadata import resolve_component_dtype
from ..modelspec import ModelSpec
from ..registry import _layer_registry, register_layer
from .base_layer import (
    AttentionLayer, DecodeLayerSpec, LayerSpec, LinearLayer, MixtureOfExpertsLayer,
    NormLayer, ParallelLmLayer, ParallelSpec, VocabEmbeddingLayer, WeightSpec,
    _KernelLayer, _WeightsOnlyLayer, _stream, RopeLayer
)
from .sparse_layer import sparse_layer


def _wdt(meta, kind: str) -> str:
    """组件在无 layer_dtypes 时的默认 dtype（spec 4.1 的 quant.method 层）。"""
    q = meta.quant
    if kind in ("mla", "attention", "dense_ffn", "mlp", "routed_experts", "experts", "mtp"):
        return q.method
    return "bf16"


def _w(meta, name: str, dims, kind: str) -> WeightSpec:
    w = WeightSpec(name=name, dims=list(dims), kind=kind)
    w.dtype = resolve_component_dtype(meta, kind, _wdt(meta, kind))
    return w


def _wformula(meta, name: str, params: int, kind: str) -> WeightSpec:
    """公式权重：单维 [params] 承载（无自然张量形状的组件项）。"""
    w = WeightSpec(name=name, dims=[params], kind=kind)
    w.dtype = resolve_component_dtype(meta, kind, _wdt(meta, kind))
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
def _mla_attn_layers(meta, tp_size, suffix, t, inp_pre, li, expand) -> list:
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
        LinearLayer(f"mla_q_a{suffix}", [t("x_pre")], [t("q_latent")],
                    op_type="mla_q_a",
                    weight=_w(meta, f"w_q_a{suffix}", [ql, h], "mla"),
                    parallel=ParallelSpec(), attrs_extra={"dim": ql, "tp": None}),
        NormLayer(f"norm_q{suffix}", [t("q_latent")], [t("q_latent_norm")], hidden=ql,
                          wkind="mla"),
        LinearLayer(f"mla_q_b{suffix}", [t("q_latent_norm")], [t("q")],
                    op_type="mla_q_b",
                    weight=_w(meta, f"w_q_b{suffix}", [nh * (qn + qr), ql], "mla"),
                    parallel=ParallelSpec(),
                    attrs_extra={"tp": "column",
                                 "heads_per_card": nh // tp_size,
                                 "nope": qn, "rope": qr}),
        
        # q nope rope split
        _KernelLayer(f"q_split{suffix}", "split",
                        [t("q")], [t("qn"), t("qr")],
                        attrs={"axis":-1, "split_ratio":[qn/qr, 1]}),
        
        LinearLayer(f"mla_kv_a{suffix}", [t("x_pre")], [t("kv_latent")],
                    op_type="mla_kv_a",
                    weight=_w(meta, f"w_kv_a{suffix}", [kl + qr, h], "mla"),
                    parallel=ParallelSpec(), attrs_extra={"dim": kl + qr, "tp": None}),
        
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
        
        # absorb k
        _KernelLayer(f"reshape_qn{suffix}", "reshape",
                                [t("qn")], [t("qn_4d")],
                                attrs={"axis":[[2]], "shapes":[[nh, qn]]}),
        _KernelLayer(f"transpose_qn{suffix}", "transpose",
                                        [t("qn_4d")], [t("qn_4dt")],
                                        attrs={"permute":[2,0,1,3]}),
        
        LinearLayer(f"absorb_k{suffix}", [t("qn_4dt")], [t("qn_absorbk")],
                        op_type="bmm",
                        weight=_w(meta, f"w_qn_absorbk{suffix}", [nh, kl, qn], "mla"),
                        parallel=ParallelSpec(), attrs_extra={"dim": nh, "tp": None}),
        _KernelLayer(f"post_transpose_q{suffix}", "transpose",
                                                [t("qn_absorbk")], [t("qn_absorbkt")],
                                                attrs={"permute":[1,2,0,3]}),
        _KernelLayer(f"post_reshape_q{suffix}", "reshape",
                                        [t("qn_absorbkt")], [t("qn_3d")],
                                        attrs={"axis":[[2,3]], "shapes":[[nh*kl]]}),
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
                       parallel=ParallelSpec(
                           mode="kv_heads",
                           num_heads_per_card=nh // tp_size,
                           num_kv_heads_per_card=nh // tp_size),
                       **extra),
        _KernelLayer(f"reshape_attn{suffix}", "reshape",
                        [t("ctx")], [t("ctx_4d")],
                        attrs={"axis":[[2]], "shapes":[[nh, kl]]}),
        _KernelLayer(f"transpose_attn{suffix}", "transpose",
                        [t("ctx_4d")], [t("ctx_4dt")],
                        attrs={"permute":[2,0,1,3]}),
        LinearLayer(f"absorb_v{suffix}", [t("ctx_4dt")], [t("ctx_absorbv")],
                        op_type="bmm",
                        weight=_w(meta, f"w_qn_absorbv{suffix}", [nh, vd, kl], "mla"),
                        parallel=ParallelSpec(), attrs_extra={"dim": nh, "tp": None}),
        _KernelLayer(f"post_transpose_attn{suffix}", "transpose",
                                                [t("ctx_absorbv")], [t("ctx_absorbvt")],
                                                attrs={"permute":[1,2,0,3]}),
        _KernelLayer(f"post_reshape_attn{suffix}", "reshape",
                                        [t("ctx_absorbvt")], [t("ctx_3d")],
                                        attrs={"axis":[[2,3]], "shapes":[[nh*vd]]}),
        LinearLayer(f"mla_o_proj{suffix}", [t("ctx_3d")], [t("attn_out")],
                    op_type="mla_o_proj",
                    weight=_w(meta, f"w_o{suffix}", [h, nh * vd], "mla"),
                    parallel=ParallelSpec(mode="row"),
                    attrs_extra={"dim": h, "tp": "row"}),
        NormLayer(f"norm_post{suffix}", [t("attn_out"), t("x_pre") if li == 0 else t("x_pre_residual")], [t("x_post"), t("y_attn_residual")], hidden=h,
                                  wkind="mla")
    ]
    return pre_attn_layers + indexer_layers + post_attn_layers


def _v32_indexer_layer(meta, suffix, t, in_pre) -> _WeightsOnlyLayer:
    """V32 indexer：idx_q [ni*ci, ql] + idx_k [ni, h] + idx_s [2h*ci + 5ci]。"""
    ql = meta.q_lora_rank or 0
    h = meta.hidden_size
    ni = meta.index_n_heads or 0
    ci = meta.index_head_dim or 0
    qr = meta.qk_rope_head_dim or 0
    mpe = meta.max_position_embeddings
    
    indexer_layers = [
            LinearLayer(f"indexer_qr_{suffix}", [in_pre[0]], [t("indexer_qr")],
                        op_type="matmul",
                        weight=_w(meta, f"indexer_qr.weight{suffix}", [ni*ci, ql], "indexer"),
                        parallel=ParallelSpec(), attrs_extra={}),
            LinearLayer(f"indexer_hidden_state{suffix}", [in_pre[1]], [t("indexer_hidden_state")],
                                    op_type="matmul",
                                    weight=_w(meta, f"indexer_hinden_state.weight{suffix}", [ni+ci, h], "indexer"),
                                    parallel=ParallelSpec(), attrs_extra={}),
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


@register_layer("mla_moe")
def _mla_moe_decode_layer(meta, tp_size, li, expand, inp=None):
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
    layers = _mla_attn_layers(meta, tp_size, suffix, t, inp, li, expand)
    layers += [
        LinearLayer(f"moe_router{suffix}", [t("x_post")], [t("routing")],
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
                              parallel=ParallelSpec(mode="experts",
                                                    out_per_card=ex // tp_size),
                              fused=True),
    ]
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0_moe", depth=li,
                         layer_type="mla_moe", num_layers=1)
    for layer in layers:
        dl.add(layer)
    return dl


@register_layer("mla_dense")
def _mla_dense_decode_layer(meta, tp_size, li, expand, inp=None):
    """V3/V32 前缀 dense 层：MLA + gateup/silu/down（kind="dense_ffn"）
    + mla_norms（+ V32 indexer）。折叠时后缀 _dense 与 mla_moe 区分。"""
    h = meta.hidden_size
    inter = meta.intermediate_size
    suffix = f"_l{li}" if expand else ""
    t = (lambda name: f"{name}{suffix}")
    if inp is None:
        inp = ["x_embed" if li == 0 else _stream("y_mlp", li - 1, expand), "x_pos"]
    layers = _mla_attn_layers(meta, tp_size, suffix, t, inp, li, expand)
    layers += [
        LinearLayer(f"gateup{suffix}", [t("x_post")], [t("gateup_out")],
                    op_type="gateup_proj",
                    weight=_w(meta, f"w_gateup{suffix}", [2 * inter, h], "dense_ffn"),
                    parallel=ParallelSpec(mode="column", axis=0)),
        _KernelLayer(f"activation{suffix}", "silu_mul",
                     [t("gateup_out")], [t("act")], attrs={}),
        LinearLayer(f"down{suffix}", [t("act")], [t("y_mlp")],
                    op_type="down_proj",
                    weight=_w(meta, f"w_down{suffix}", [h, inter], "dense_ffn"),
                    parallel=ParallelSpec(mode="row", axis=0)),
    ]
    
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0_dense", depth=li,
                         layer_type="mla_dense", num_layers=1)
    for layer in layers:
        dl.add(layer)
    return dl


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
def _v4_decode_layer(meta, tp_size, li, expand):
    """V4 层：lt/mlp_type/输入流由调度推导（li 为实际层下标；折叠时为该
    layer_type 首次出现下标）。"""
    layers, mlps = _v4_schedules(meta)
    lt = layers[li]
    mlp_type = mlps[li] if li < len(mlps) else "moe"
    if expand:
        inp = "x_embed" if li == 0 else _stream("y_mlp", li - 1, True)
    else:
        distinct = list(dict.fromkeys(layers))
        pos = distinct.index(lt)
        inp = "x_embed" if pos == 0 else f"y_mlp_{distinct[pos - 1]}"
    return _v4_layer(meta, tp_size, li, expand, lt, mlp_type, inp)


def _v4_layer(meta, tp_size, li, expand, lt, mlp_type, inp_stream) -> DecodeLayerSpec:
    h = meta.hidden_size
    hd = meta.head_dim
    mi = meta.moe_intermediate_size or meta.intermediate_size
    ex = meta.n_routed_experts or meta.num_experts or 0
    topk = meta.num_experts_per_tok or 1
    nh = meta.num_attention_heads
    nkv = meta.num_key_value_heads
    suffix = f"_l{li}" if expand else f"_{lt}"
    t = (lambda name: f"{name}{suffix}")
    layers = [
        NormLayer(f"norm_pre{suffix}", [inp_stream], [t("x_pre")], hidden=h),
        _KernelLayer(f"hc_expand{suffix}", "hc_expand",
                     [t("x_pre"), t("x_pre")], [t("hc_states")],
                     attrs={"hc_mult": meta.hc_mult or 1, "hidden": h}),
    ]
    if lt == "sliding_attention":
        qkv_dim = (nh + 2 * nkv) * hd
        w_qkv = _w(meta, f"w_qkv{suffix}", [qkv_dim, h], "attention")
        w_qkv.buffer = True          # 公式 attn 权重已承载；张量留供 infershape/traffic
        w_o = _w(meta, f"w_o{suffix}", [h, nh * hd], "attention")
        w_o.buffer = True
        layers.extend([
            LinearLayer(f"qkv_proj{suffix}", [t("hc_states")], [t("qkv")],
                        op_type="qkv_proj", weight=w_qkv,
                        parallel=ParallelSpec(mode="column",
                                              out_per_card=qkv_dim // tp_size),
                        attrs_extra={"head_dim": hd, "hidden": h}),
            AttentionLayer(f"attn{suffix}", [t("qkv")], [t("ctx")],
                           impl="sliding", num_heads=nh,
                           num_kv_heads=nkv, head_dim=hd,
                           parallel=ParallelSpec(
                               mode="kv_heads",
                               num_heads_per_card=nh // tp_size,
                               num_kv_heads_per_card=nkv // tp_size),
                           window=meta.sliding_window),
            LinearLayer(f"o_proj{suffix}", [t("ctx")], [t("attn_out")],
                        op_type="o_proj", weight=w_o,
                        parallel=ParallelSpec(mode="row"),
                        attrs_extra={"hidden": h}),
        ])
    else:
        r = meta.compress_rates.get(lt,
                                    4 if lt == "compressed_sparse_attention" else 128)
        op_type = ("compressor_csa" if lt == "compressed_sparse_attention"
                   else "compressor_hca")
        layers.extend([
            _KernelLayer(f"{op_type}{suffix}", op_type, [t("hc_states")], [t("csum")],
                         attrs={"ratio": r, "head_dim": hd}),
            _KernelLayer(f"indexer_q{suffix}", "indexer_q", [t("hc_states")], [t("iq")],
                         attrs={"heads": meta.index_n_heads or 0,
                                "head_dim": meta.index_head_dim or 0}),
            _KernelLayer(f"indexer_k{suffix}", "indexer_k", [t("csum")], [t("ik")],
                         attrs={"heads": meta.index_n_heads or 0,
                                "head_dim": meta.index_head_dim or 0}),
            _KernelLayer(f"indexer_score{suffix}", "indexer_score",
                         [t("iq"), t("ik")], [t("scores")],
                         attrs={"topk": meta.index_topk or 0}),
            _KernelLayer(f"indexer_topk{suffix}", "indexer_topk",
                         [t("scores"), t("csum")], [t("sel")],
                         attrs={"topk": meta.index_topk or 0}),
            AttentionLayer(f"sparse_attn{suffix}",
                           [t("hc_states"), t("csum"), t("sel")], [t("ctx")],
                           impl="sparse_attn", num_heads=nh, num_kv_heads=nkv,
                           head_dim=hd, window=None, ratio=r,
                           index_topk=meta.index_topk or 0,
                           parallel=ParallelSpec(
                               mode="kv_heads",
                               num_heads_per_card=nh // tp_size,
                               num_kv_heads_per_card=nkv // tp_size)),
            _KernelLayer(f"grouped_o_a{suffix}", "grouped_o_a", [t("ctx")],
                         [t("o_latent")],
                         attrs={"out_dim": meta.o_lora_rank or 0,
                                "groups": meta.o_groups or 1}),
            _KernelLayer(f"o_b{suffix}", "o_b", [t("o_latent")], [t("attn_out")],
                         attrs={"hidden": h}),
        ])
    layers.extend([
        _KernelLayer(f"attn_residual{suffix}", "residual_add",
                     [t("attn_out"), t("x_pre")], [t("x_post")],
                     attrs={"mode": "attn"}),
        _KernelLayer(f"hc_collapse{suffix}", "hc_collapse", [t("x_post")], [t("y_hc")],
                     attrs={"hidden": h}),
    ])
    if mlp_type == "hash_moe":
        layers.append(_KernelLayer(f"hash_moe_router{suffix}", "hash_moe_router",
                                   [t("y_hc")], [t("routing")],
                                   attrs={"num_experts": ex}))
    else:
        layers.append(_KernelLayer(f"moe_router{suffix}", "moe_router",
                                   [t("y_hc")], [t("routing")],
                                   attrs={"num_experts": ex,
                                          "num_experts_per_tok": topk}))
    layers.extend([
        MixtureOfExpertsLayer(f"moe_experts{suffix}", [t("y_hc"), t("routing")],
                              [t("expert_out")],
                              num_experts=ex,
                              num_experts_per_tok=topk,
                              shared_experts=meta.num_shared_experts or 0,
                              intermediate=mi, hidden_size=h,
                              weight=_w(meta, f"w_moe{suffix}", [1], "routed_experts"),
                              parallel=ParallelSpec(mode="experts",
                                                    out_per_card=ex // tp_size),
                              fused=True),
        _KernelLayer(f"moe_residual{suffix}", "residual_add",
                     [t("expert_out"), t("y_hc")], [t("y_mlp")],
                     attrs={"mode": "mlp"}),
    ])
    # R18 公式权重承载（旧 V4 count 逐项对齐）；mhc gate（m²h）全模型一份，
    # 由 build_deepseek_spec 挂模型级组（折叠 num_layers 会复制层内权重）。
    layers.append(_WeightsOnlyLayer(
        f"mhc{suffix}",
        weight=[_wformula(meta, f"mhc_e{suffix}", _mhc_each(meta), "mhc"),
                _wformula(meta, f"mhc_c{suffix}", _mhc_each(meta), "mhc")]))
    layers.append(_WeightsOnlyLayer(
        f"attn_params{suffix}",
        weight=[_wformula(meta, f"attn{suffix}", _attention_params(meta), "attention")]))
    if lt != "sliding_attention":
        comp_kind = ("compressor_csa" if lt == "compressed_sparse_attention"
                     else "compressor_hca")
        layers.append(_WeightsOnlyLayer(
            f"comp{suffix}",
            weight=[_wformula(meta, f"comp{suffix}", _compressor_params(meta, lt),
                              comp_kind)]))
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else f"layer0_{lt}", depth=li,
                         layer_type=lt, num_layers=1)
    for layer in layers:
        dl.add(layer)
    return dl


# ---------------------------------------------------------------------------
# ModelSpec 组装
# ---------------------------------------------------------------------------
def _mtp_spec(meta) -> DecodeLayerSpec:
    w = _wformula(meta, "mtp", _mtp_each(meta), "mtp")
    w.active_params = 0          # 预测层不参与单 token 激活路径
    dl = DecodeLayerSpec(name="mtp", depth=meta.num_hidden_layers,
                         layer_type="mtp", num_layers=meta.num_nextn_predict_layers)
    dl.add(_WeightsOnlyLayer("mtp_params", weight=[w]))
    return dl


def _add_v3_layers(ms, meta, tp_size, expand) -> str:
    """V3/V32：mla_dense × n_dense + mla_moe × n_sparse（折叠两 spec /
    展开逐层）；返回尾流名。"""
    L = meta.num_hidden_layers
    n_dense = min(meta.first_k_dense_replace or 0, L)
    build_dense = _layer_registry.builder("mla_dense")
    build_moe = _layer_registry.builder("mla_moe")
    if expand:
        for li in range(L):
            builder = build_dense if li < n_dense else build_moe
            ms.add_decode_layer(builder(meta, tp_size, li, True))
        return _stream("y_mlp", L - 1, True)
    tail = ["x_embed", "x_pos"]
    if n_dense:
        dl = build_dense(meta, tp_size, 0, True)
        dl.num_layers = n_dense
        ms.add_decode_layer(dl)
        tail = ["y_mlp_l0", "y_attn_residual_l0", "x_pos"]
    if L - n_dense:
        dl = build_moe(meta, tp_size, 1, True, inp= tail if n_dense else None)
        dl.num_layers = L - n_dense
        ms.add_decode_layer(dl)
        tail = ["y_mlp_l1", "y_attn_residual_l1"]
    return tail


def _add_v4_layers(ms, meta, tp_size, expand) -> str:
    """V4：Counter(layer_types) 折叠（每 lt 一个 spec）/ 逐层（展开）。"""
    layers, _ = _v4_schedules(meta)
    build = _layer_registry.builder("v4_moe")
    if expand:
        for li in range(len(layers)):
            ms.add_decode_layer(build(meta, tp_size, li, True))
        return _stream("y_mlp", len(layers) - 1, True)
    counts = Counter(layers)
    seen = set()
    tail = "x_embed"
    for li, lt in enumerate(layers):
        if lt in seen:
            continue
        seen.add(lt)
        dl = build(meta, tp_size, li, False)
        dl.num_layers = counts[lt]
        ms.add_decode_layer(dl)
        tail = f"y_mlp_{lt}"
    return tail


def build_deepseek_spec(meta, tp_size: int, expand: bool,
                        profile=None) -> ModelSpec:
    """DeepSeek 全家族 ModelSpec 组装（R18：spec 权重承载与旧 profile.count
    逐项对齐；家族判定用 meta.arch_family）。"""
    h = meta.hidden_size
    ms = ModelSpec(id=meta.architecture or "", architecture=meta.architecture or "",
                   config_path=meta.config_path or "")
    ms.add_embed(VocabEmbeddingLayer(
        "embed", ["input_ids"], ["x_embed"],
        weight=_w(meta, "embed.weight", [meta.vocab_size, h], "embed")))
    if _is_v4(meta):
        tail = _add_v4_layers(ms, meta, tp_size, expand)
    else:
        tail = _add_v3_layers(ms, meta, tp_size, expand)
    if meta.num_nextn_predict_layers:
        ms.add_decode_layer(_mtp_spec(meta))
    tail_lm = [
        NormLayer("norm_final", tail, ["y_n", "y_n_residual"], hidden=h, wkind="norm_final"),
        ParallelLmLayer("lm_head", ["y_n"], ["logits"],
                        weight=_w(meta, "lm_head.weight", [meta.vocab_size, h], "lm_head"),
                        parallel=ParallelSpec(mode="column",
                                              out_per_card=meta.vocab_size // tp_size)),
        LayerSpec("softmax", ["logits"], ["probs"], kernel="softmax"),
    ]
    if _is_v4(meta):
        # 旧式 mhc = mhc_each*2L + m²h：gate 全模型一份（模型级组按 ×1 计）
        tail_lm.append(_WeightsOnlyLayer(
            "mhc_gate",
            weight=[_wformula(meta, "mhc_gate", (meta.hc_mult or 1) ** 2 * h, "mhc")]))
    ms.add_lm_head(tail_lm)
    return ms
