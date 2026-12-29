"""DeepSeek 的输入、输出和 MTP 预测层。MTP 以公式权重承载，不计入单步激活。"""
from ..core import DecodeLayerSpec, LayerSpec, NormLayer, _KernelLayer
from ..embedding import ParallelLmLayer, VocabEmbeddingLayer
from .mhc import collapse
from .weights import make_weight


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


def mtp_layer(meta, tail) -> DecodeLayerSpec:
    """MTP 预测块（R21：权重挂计算层）——mtp_block 算子消费尾流、承载
    公式 WeightSpec（active=0，不参与单 token 激活路径）。"""
    w = make_weight(meta, "mtp", [_mtp_each(meta)], "mtp")
    w.active_params = 0
    dl = DecodeLayerSpec(name="mtp", depth=meta.num_hidden_layers,
                         layer_type="mtp", num_layers=meta.num_nextn_predict_layers)
    mtp_in = tail[0] if isinstance(tail, (list, tuple)) else tail
    dl.add(_KernelLayer("mtp_block", "mtp_block", [mtp_in], ["mtp_out"],
                        weight=[w], attrs={"op_type": "mtp_block"}))
    return dl


def embedding_layers(meta, parallel):
    yield VocabEmbeddingLayer('embed', ['input_ids'], ['x_embed'],
                              weight=make_weight(meta, 'embed.weight', [meta.vocab_size, meta.hidden_size], 'embed'),
                              parallel=parallel)
    if _is_v4(meta):
        yield _KernelLayer('embed_hc_unsqueeze', 'unsqueeze', ['x_embed'], ['x_embed_unsqueeze'],
                           attrs={'axis': [-2]})
        yield _KernelLayer('embed_hc_expand', 'expand', ['x_embed_unsqueeze'], ['x_embed_unsqueeze_expand'],
                           attrs={'op_type': 'hc_expand', 'axis': [-2], 'values': [meta.hc_mult or 1]})


def output_layers(meta, parallel, tail):
    h = meta.hidden_size
    if _is_v4(meta):
        yield collapse(meta, tail)
        tail = ['hc_head_output']
    yield NormLayer('norm_final', tail, ['y_n', 'y_n_residual'], hidden=h, wkind='norm_final')
    yield ParallelLmLayer('lm_head', ['y_n'], ['logits'],
                          weight=make_weight(meta, 'lm_head.weight', [meta.vocab_size, h], 'lm_head'), parallel=parallel)
    yield LayerSpec('softmax', ['logits'], ['probs'], kernel='softmax')
