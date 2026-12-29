"""V3.2 的索引投影与 V4 CSA 的压缩索引链，最终均交给 sparse_layer 选择候选。"""
from ..attention import RopeLayer
from ..compress_layer import compress_layer
from ..core import NormLayer, _KernelLayer
from ..linear import ReplicateLinearLayer
from ..sparse_layer import sparse_layer
from .weights import make_weight


def v32_indexer(meta, suffix, t, in_pre):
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
                        weight=make_weight(meta, f"indexer_qr.weight{suffix}", [ni*ci, ql], "indexer"),
                        parallel=None, attrs_extra={}),
            ReplicateLinearLayer(f"indexer_hidden_state_{suffix}", [in_pre[1]], [t("indexer_hidden_state")],
                                    op_type="matmul",
                                    weight=make_weight(meta, f"indexer_hinden_state.weight{suffix}", [ni+ci, h], "indexer"),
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


def v4_indexer(meta, suffix, t, position, ratio):
    """CSA 独有的两条前置投影及带独立命名空间的索引 KV 压缩。"""
    h = meta.hidden_size
    heads = meta.index_n_heads or 0
    pre = [
        ReplicateLinearLayer(f'indexer_score_{suffix}', [t('x_mhc_input_norm')], [t('indexer_score')],
                             op_type='matmul', weight=make_weight(meta, f'indexer_score_{suffix}.weight',
                                                                  [heads * 4, h], 'indexer')),
        ReplicateLinearLayer(f'indexer_weight_{suffix}', [t('x_mhc_input_norm')], [t('indexer_weight')],
                             op_type='matmul', weight=make_weight(meta, f'indexer_weight_{suffix}.weight',
                                                                  [heads, h], 'indexer')),
    ]
    inputs = [t('mla_q'), t('indexer_score'), t('indexer_weight'), position]
    layers, outputs = _v4_indexer_layer(meta, suffix, t, inputs, {'ratio': ratio, 'kv_types': {1: 'ratio'}})
    return pre + layers, outputs


def _v4_indexer_layer(meta, suffix, t, in_pre, indexer_attrs):
    """V4 indexer：idx_q [ni*ci, ql] + idx_k [ni, h] + idx_s [2h*ci + 5ci]。"""
    ql = meta.q_lora_rank or 0
    ni = meta.index_n_heads or 0
    ci = meta.index_head_dim or 0
    qr = meta.qk_rope_head_dim or 0
    mpe = meta.max_position_embeddings
    r = int((indexer_attrs or {}).get("ratio") or 4)

    indexer_layers = [
            ReplicateLinearLayer(f"indexer_qr_{suffix}", [in_pre[0]], [t("indexer_qr")],
                        op_type="matmul",
                        weight=make_weight(meta, f"indexer_qr.weight{suffix}", [ni*ci, ql], "indexer"),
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
