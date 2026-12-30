"""V3/V3.2 的 MLA、吸收态 K/V 投影和 dense / MoE Decoder 模板。"""
from ...structure.registry import register_layer
from ..attention import AttentionLayer, RopeLayer
from ..core import DecodeLayerSpec, NormLayer, _KernelLayer, _stream
from ..linear import ColumnParallelLinearLayer, ReplicateLinearLayer, RowParallelLinearLayer
from ..moe import MixtureOfExpertsLayer
from .indexer import v32_indexer
from .weights import make_weight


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
    extra["cache_value_dim"] = kl
    if meta.arch_family == "deepseek_v32":
        # V3.2 吸收态 Attention 只有 latent K 参与持久 KV cache；
        # kv_latent_nope_norm 作为本地 latent 输入保留，不走 KV layout。
        extra["cache_k_only"] = True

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
                    weight=make_weight(meta, f"w_q_a{suffix}", [ql, h], "mla"),
                    parallel=None, attrs_extra={}),
        NormLayer(f"norm_q{suffix}", [t("q_latent")], [t("q_latent_norm")], hidden=ql,
                          wkind="mla"),
        ColumnParallelLinearLayer(f"mla_q_b{suffix}", [t("q_latent_norm")], [t("q")],
                    op_type="mla_q_b",
                    weight=make_weight(meta, f"w_q_b{suffix}", [nh * (qn + qr), ql], "mla"),
                    parallel=parallel, attention_projection=True,
                    attrs_extra={"nope": qn, "rope": qr}),

        # q nope rope split
        _KernelLayer(f"q_split{suffix}", "split",
                        [t("q")], [t("qn"), t("qr")],
                        attrs={"axis":-1, "split_ratio":[qn/qr, 1]}),

        # KV 投影到单 latent（kl+qr）：缓存从逐头 MHA KV 降为 MQA latent，
        # 这是 MLA 省显存的核心；latent 全卡一致故不切分（tp=None）
        ReplicateLinearLayer(f"mla_kv_a{suffix}", [t("x_pre")], [t("kv_latent")],
                    op_type="mla_kv_a",
                    weight=make_weight(meta, f"w_kv_a{suffix}", [kl + qr, h], "mla"),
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
                        weight=make_weight(meta, f"w_qn_absorbk{suffix}", [nh, kl, qn], "mla"),
                        parallel=parallel, attention_projection=True, attrs_extra={"dim": nh, "tp": None}),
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
        indexer_layers, out_post = v32_indexer(meta, suffix, t, indexer_in_pre)

    post_attn_layers = [
        AttentionLayer(f"attn_mla{suffix}", [t("q_3d"), t("kv_latent_k"), t("kv_latent_nope_norm")]+out_post, [t("ctx")],
                       impl= "sparse_mla" if meta.arch_family == "deepseek_v32" else "mla", num_heads=nh,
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
                        weight=make_weight(meta, f"w_qn_absorbv{suffix}", [nh, vd, kl], "mla"),
                        parallel=parallel, attention_projection=True, attrs_extra={"dim": nh, "tp": None}),
        _KernelLayer(f"post_transpose_attn{suffix}", "transpose",
                                                [t("ctx_absorbv")], [t("ctx_absorbvt")],
                                                attrs={"permute":[1,2,0,3]}),
        _KernelLayer(f"post_reshape_attn{suffix}", "reshape",
                                        [t("ctx_absorbvt")], [t("ctx_3d")],
                                        attrs={"axis":[[2,3]], "shapes":[[-1]]}),
        RowParallelLinearLayer(f"mla_o_proj{suffix}", [t("ctx_3d")], [t("attn_out")],
                    op_type="mla_o_proj",
                    weight=make_weight(meta, f"w_o{suffix}", [h, nh * vd], "mla"),
                    parallel=parallel, attention_projection=True,
                    attrs_extra={"dim": h, "tp": "row"}),
        NormLayer(f"norm_post{suffix}", [t("attn_out"), t("x_pre") if li == 0 else t("x_pre_residual")], [t("x_post"), t("y_attn_residual")], hidden=h,
                                  wkind="mla")
    ]
    return pre_attn_layers + indexer_layers + post_attn_layers


@register_layer("mla_moe")
def moe_decoder(meta, parallel, li, expand, inp=None):
    """V3/V32 稀疏层：MLA + router（LinearLayer，[ex, h]）+ MoE（w13/w2/shared
    active=topk 份额）+ mla_norms（+ V32 indexer）。"""
    h = meta.hidden_size
    mi = meta.moe_intermediate_size or meta.intermediate_size
    ex = meta.n_routed_experts or meta.num_experts or 0
    topk = meta.num_experts_per_tok or 1
    suffix = f"_l{li}" if expand else ""
    t = (lambda name: f"{name}{suffix}")
    if inp is None:
        inp = ["x_embed" if li == 0 else _stream("y_mlp", li - 1, expand), "x_pos"]
    layers = _mla_attn_layers(meta, parallel, suffix, t, inp, li, expand)
    layers += [
        ReplicateLinearLayer(f"moe_router{suffix}", [t("x_post")], [t("routing")],
                    op_type="moe_router",
                    weight=make_weight(meta, f"router{suffix}", [ex, h], "router"),
                    attrs_extra={"num_experts": ex, "num_experts_per_tok": topk}),
        MixtureOfExpertsLayer(f"moe_experts{suffix}",
                              [t("x_post"), t("routing")], [t("y_mlp")],
                              num_experts=ex,
                              num_experts_per_tok=topk,
                              shared_experts=meta.num_shared_experts or 0,
                              intermediate=mi, hidden_size=h,
                              weight=make_weight(meta, f"w_moe{suffix}", [1], "routed_experts"),
                              parallel=parallel,
                              fused=True, quant=meta.quant),
    ]
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0_moe", depth=li,
                         layer_type="mla_moe", num_layers=1)
    for layer in layers:
        dl.add(layer)
    layer_outputs = [t("y_mlp"), t("y_attn_residual")]
    dl.stream_outputs = layer_outputs
    return dl, layer_outputs


@register_layer("mla_dense")
def dense_decoder(meta, parallel, li, expand, inp=None):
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
                    weight=make_weight(meta, f"w_gateup{suffix}", [2 * inter, h], "dense_ffn"),
                    parallel=parallel),
        _KernelLayer(f"activation{suffix}", "silu_mul",
                     [t("gateup_out")], [t("act")], attrs={}),
        RowParallelLinearLayer(f"down{suffix}", [t("act")], [t("y_mlp")],
                    op_type="down_proj",
                    weight=make_weight(meta, f"w_down{suffix}", [h, inter], "dense_ffn"),
                    parallel=parallel),
    ]

    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0_dense", depth=li,
                         layer_type="mla_dense", num_layers=1)
    for layer in layers:
        dl.add(layer)
    layer_outputs = [t("y_mlp"), t("y_attn_residual")]
    dl.stream_outputs = layer_outputs
    return dl, layer_outputs
