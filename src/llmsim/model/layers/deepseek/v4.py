"""V4/V4.1 Decoder 顺序：mHC → 稀疏注意力 → mHC → 专家 → mHC。"""
from ...structure.registry import register_layer
from ..core import DecodeLayerSpec
from ..linear import ReplicateLinearLayer
from ..moe import MixtureOfExpertsLayer
from . import mhc
from .v4_sparse import sparse_attention
from .weights import make_weight


def _experts(meta, parallel, suffix, t, mlp_type):
    h = meta.hidden_size
    mi = meta.moe_intermediate_size or meta.intermediate_size
    ex = meta.n_routed_experts or meta.num_experts or 0
    topk = meta.num_experts_per_tok or 1
    return [
        ReplicateLinearLayer(f"moe_router{suffix}", [t("y_hc")], [t("routing")],
                            op_type="moe_router",
                            weight=make_weight(meta, f"router{suffix}", [ex, h], "router"),
                            attrs_extra={"num_experts": ex, "num_experts_per_tok": topk}),
        MixtureOfExpertsLayer(f"moe_experts{suffix}", [t("y_hc"), t("routing")],
                              [t("y_mlp")],
                              num_experts=ex,
                              num_experts_per_tok=topk,
                              shared_experts=meta.num_shared_experts or 0,
                              intermediate=mi, hidden_size=h,
                              weight=make_weight(meta, f"w_moe{suffix}", [1], "routed_experts"),
                              parallel=parallel,
                              fused=True, quant=meta.quant, mlp_type=mlp_type, vocab_size=meta.vocab_size)
    ]


@register_layer('v4_moe')
def v4_decoder(meta, parallel, li, expand, current_layers, inp=None, *, distinguish_mlp=False):
    """li 用于读取模型调度，current_layers 是展开或折叠后当前块的编号。"""
    layer_type = meta.layer_types[li]
    mlp_type = meta.mlp_layer_types[li]
    suffix = f'_l{current_layers}' if expand else f'_{layer_type}'
    # 只为同一注意力下的不同折叠模板隔离算子、激活和权重名。
    if distinguish_mlp:
        suffix += f'_{mlp_type}'

    def t(name):
        return name + suffix

    layers = mhc.before_attention(meta, suffix, t, inp[0])
    layers.extend(sparse_attention(meta, parallel, suffix, t, inp[-1], layer_type))
    layers.extend(mhc.between_attention_and_moe(meta, suffix, t, inp[0]))
    layers.extend(_experts(meta, parallel, suffix, t, mlp_type))
    layers.append(mhc.after_moe(meta, suffix, t))
    outputs = [t('mlp_post_residual_mhc')]
    block = DecodeLayerSpec(name=f'layer{current_layers}' if expand else f'layer0{suffix}',
                            depth=current_layers, layer_type=layer_type, sub_layers=layers, stream_outputs=outputs)
    return block, outputs
