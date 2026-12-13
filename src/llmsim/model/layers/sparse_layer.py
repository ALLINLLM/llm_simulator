from .base_layer import _KernelLayer

def sparse_layer(meta, suffix, t, in_pre, indexer_attrs=None):
    index_topk = meta.index_topk
    ni = meta.index_n_heads or 0
    q, kv, weight = in_pre
    indexer_attrs["num_heads"] = ni
    layers = [
        _KernelLayer(f"indexer_sparse_attn_mqa_logists{suffix}", "mqa_logists",
                                                [q, kv, weight],
                                                [t("indexer_mqa_logists")], 
                                                attrs=indexer_attrs),
        _KernelLayer(f"indexer_sparse_attn_topk{suffix}", "topk",
                                                        [t("indexer_mqa_logists")],
                                                        [t("indexer_sparse_attn_topk_value"), t("indexer_sparse_attn_topk_indices")], 
                                                        attrs={"topk": index_topk}),
    ]
    out_post = [t("indexer_sparse_attn_topk_value"), t("indexer_sparse_attn_topk_indices")]
    return layers, out_post