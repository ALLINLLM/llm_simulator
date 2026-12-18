"""稀疏注意力的 indexer 选择段：indexer 打分（mqa logits）+ topk 选 token。

输出 topk value/indices 追加到 AttentionLayer(sparse_attn) 的输入，由注意力
按索引只读取被选中的 KV——这是 V32/V4 稀疏注意力节省 KV 访存量的建模入口。
"""
from .base_layer import _KernelLayer

def sparse_layer(meta, suffix, t, in_pre, indexer_attrs=None):
    """indexer 打分：q/kv/weight 经 mqa_logists 出 MQA 形式 logits（单 KV
    latent、多索引头），再 topk 选 index_topk 个 token。"""
    attrs = dict(indexer_attrs or {})
    attrs["num_heads"] = meta.index_n_heads or 0
    index_topk = meta.index_topk
    ni = meta.index_n_heads or 0
    q, kv, weight = in_pre
    layers = [
        _KernelLayer(f"indexer_sparse_attn_mqa_logists{suffix}", "mqa_logists",
                                                [q, kv, weight],
                                                [t("indexer_mqa_logists")],
                                                attrs=attrs),
        # 只选索引：topk 产出被选中 token 的 value/indices，
        # 实际 KV 读取发生在 sparse_attn 内按 indices 稀疏取数
        _KernelLayer(f"indexer_sparse_attn_topk{suffix}", "topk",
                                                        [t("indexer_mqa_logists")],
                                                        [t("indexer_sparse_attn_topk_value"), t("indexer_sparse_attn_topk_indices")],
                                                        attrs={"op_type": "indexer_topk",
                                                               "topk": index_topk}),
    ]
    out_post = [t("indexer_sparse_attn_topk_value"), t("indexer_sparse_attn_topk_indices")]
    return layers, out_post
