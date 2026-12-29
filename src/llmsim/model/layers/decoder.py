"""通用 dense / MoE Decoder 模板。两者共用 Attention 主干和残差流。"""
from ..metadata.attributes import ModelMeta
from ..metadata.dtypes import resolve_component_dtype
from ..structure.parallel import ParallelConfig
from ..structure.registry import register_layer
from .attention import AttentionLayer, RopeLayer
from .core import DecodeLayerSpec, NormLayer, WeightSpec, _KernelLayer, _stream
from .linear import (ColumnParallelLinearLayer, QKVColumnParallelLinearLayer,
                     ReplicateLinearLayer, RowParallelLinearLayer)
from .moe import MixtureOfExpertsLayer


def _layers_dtype(meta) -> str:
    """generic 层权重 dtype：layer_dtypes(mlp) > quant.method（fp8 模型 → fp8）。"""
    return resolve_component_dtype(meta, "layers", meta.quant.method)


def _wq(meta, name: str, dims, kind: str) -> WeightSpec:
    """generic builder 权重：dtype 解析 + scale 绑定（R25，随 weight 管理）。"""
    w = WeightSpec(name=name, dims=list(dims), dtype=_layers_dtype(meta), kind=kind)
    w.bind_scale(meta.quant)
    return w


def _qkv_projection_split(meta, parallel, li, p):
    """按投影权重实际分组拆 Q/K/V，DCP 只在后续 Attention 边界收集 Q。"""
    q = meta.num_attention_heads // parallel.attention_tp_size
    kv = max(1, meta.num_key_value_heads // parallel.attention_tp_size)
    return _KernelLayer(f'layer{li}_qkv_split', 'split', [p('qkv')], [p('q'), p('k'), p('v')],
                        attrs={'axis': -1, 'split_ratio': [q, kv, kv]})


def _qkv_layer(meta, parallel, li, expand, p):
    """构造 QKV 融合投影层：输出维 = (n_h + 2·n_kv_h)·hd，TP 按 head 粒度切分。"""
    h = meta.hidden_size
    n_out = meta.num_attention_heads + 2 * meta.num_key_value_heads
    qkv_dim = n_out * meta.head_dim
    return QKVColumnParallelLinearLayer(f"layer{li}_qkv" if expand else "layer0_qkv",
                       [p("x_pre")], [p("qkv")], op_type="qkv_proj",
                       weight=_wq(meta, f"layer{li}_qkv.weight", [qkv_dim, h], "layers"),
                       parallel=parallel,
                       attrs_extra={"num_attention_heads":meta.num_attention_heads,
                                    "num_key_value_heads":meta.num_key_value_heads,
                                    "head_dim":meta.head_dim
                                    })


def _attention_prefix(meta, parallel, li, expand, p):
    h = meta.hidden_size
    inputs = ['x_embed'] if li == 0 else [_stream('y_mlp', li - 1, expand),
                                          _stream('y_attn_residual', li - 1, expand)]
    outputs = [p('x_pre')] if li == 0 else [p('x_pre'), p('x_pre_residual')]
    return [
        NormLayer(f'norm_pre{li}' if expand else 'norm_pre', inputs, outputs, hidden=h),
        _qkv_layer(meta, parallel, li, expand, p),
        _qkv_projection_split(meta, parallel, li, p),
        RopeLayer(f"layer{li}_rotary" if expand else "layer0_rotary",
                  ["x_pos", p("q"), p("k")], [p("q_o"), p("k_o")], head_dim=meta.head_dim, max_position_embeddings=meta.max_position_embeddings, rotary_dim=meta.qk_rope_head_dim),
        AttentionLayer(f"layer{li}_attn" if expand else "layer0_attn",
                       [p("q_o"), p("k_o"), p("v")], [p("ctx")],
                       impl="sdpa", num_heads=meta.num_attention_heads,
                       num_kv_heads=meta.num_key_value_heads, head_dim=meta.head_dim,
                       parallel=parallel),
        RowParallelLinearLayer(f"layer{li}_o" if expand else "layer0_o_proj",
                    [p("ctx")], [p("attn_out")], op_type="o_proj",
                    weight=_wq(meta, f"layer{li}_o.weight", [h, meta.num_attention_heads * meta.head_dim], "layers"),
                    parallel=parallel, attention_projection=True),
        NormLayer(f"layer{li}_norm_post" if expand else "layer0_norm_post",
                  [p("attn_out"), p("x_pre") if li == 0 else p("x_pre_residual")], [p("x_post"), p("y_attn_residual")], hidden=h),
    ]


def _decoder(meta, parallel, li, expand, layer_type, ffn):
    def p(name):
        return _stream(name, li, expand)

    layers = _attention_prefix(meta, parallel, li, expand, p)
    layers.extend(ffn(meta, parallel, li, expand, p))
    return DecodeLayerSpec(name=f'layer{li}' if expand else 'layer0', depth=li, layer_type=layer_type,
                           num_layers=1 if expand else meta.num_hidden_layers, sub_layers=layers,
                           stream_outputs=[p('y_mlp'), p('y_attn_residual')])


def _dense_ffn(meta, parallel, li, expand, p):
    h, ih = meta.hidden_size, meta.intermediate_size
    return [
        ColumnParallelLinearLayer(f"layer{li}_gateup" if expand else "layer0_gate_up",
                            [p("x_post")], [p("gateup_out")], op_type="gateup_proj",
                            weight=_wq(meta, f"layer{li}_gateup.weight", [ih*2, h], "layers"),
                            parallel=parallel),
        _KernelLayer(f"layer{li}_activation", "silu_mul",
                                 [p("gateup_out")], [p("act")],
                                 attrs={}),
        RowParallelLinearLayer(f"layer{li}_down" if expand else "layer0_down",
                    [p("act")], [p("y_mlp")], op_type="down_proj",
                    weight=_wq(meta, f"layer{li}_down.weight", [h, ih], "layers"),
                    parallel=parallel),
    ]


def _moe_ffn(meta, parallel, li, expand, p):
    h = meta.hidden_size
    mi = meta.moe_intermediate_size or meta.intermediate_size
    n_experts = meta.num_experts or 0
    return [
        ReplicateLinearLayer(f"layer{li}_moe_router" if expand else "layer0_moe_router",
                            [p("x_post")], [p("routing")], op_type="matmul",
                            weight=_wq(meta, f"layer{li}_moe_router.weight", [n_experts, h], kind="layers"),
                            ),
        MixtureOfExpertsLayer(f"layer{li}_moe" if expand else "layer0_moe",
                              [p("x_post"), p("routing")], [p("y_mlp")],
                              num_experts=n_experts,
                              num_experts_per_tok=meta.num_experts_per_tok or 1,
                              intermediate=mi,
                              hidden_size=h,
                              weight=WeightSpec(f"layer{li}_moe.weight", [mi * n_experts, h],
                                                dtype=_layers_dtype(meta)),
                              quant=meta.quant,
                              parallel=parallel,
                              fused=True,
                              weight_kind="layers"),
    ]


@register_layer('dense')
def dense_decoder(meta: ModelMeta, parallel: ParallelConfig, li: int, expand: bool) -> DecodeLayerSpec:
    return _decoder(meta, parallel, li, expand, 'dense', _dense_ffn)


@register_layer('moe')
def moe_decoder(meta: ModelMeta, parallel: ParallelConfig, li: int, expand: bool) -> DecodeLayerSpec:
    return _decoder(meta, parallel, li, expand, 'moe', _moe_ffn)
