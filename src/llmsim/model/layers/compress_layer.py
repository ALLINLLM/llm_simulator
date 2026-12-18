"""V4 KV 压缩链的通用算子序列（compressor_csa / compressor_hca 共用）。

按压缩率 r 把 KV latent 聚合为 compressed_kv，供稀疏注意力消费，并产出
csum 压缩块位置索引；indexer 内部复用同一序列时用 ns 前缀隔离张量命名。
"""
from .base_layer import _KernelLayer

def compress_layer(meta, suffix, t, in_pre, compressor_type="compressor_csa",
                   ratio=4, ns=""):
    """V4 KV 压缩段：split/save/rope-store + compressor 主算子 + csum 位置索引
    （op_type = compressor_csa | compressor_hca，IoOp passthrough 语义）。

    ns：张量命名空间前缀（indexer 内部压缩链用 "idx_"，避免与层级压缩链
    的同名张量互相覆盖）。"""
    layers = [
        # 压缩输入 1:1 切成 kv 与 score 两路
        _KernelLayer(f"{ns}compress_split{suffix}", "split",
                                [in_pre[0]], [t(f"{ns}kv"), t(f"{ns}score")],
                                attrs={"axis":-1, "split_ratio":[1, 1]}),
        # 保存压缩前状态（IoOp passthrough，不产生计算/权重）
        _KernelLayer(f"{ns}compress_save_state{suffix}", "save_partial_state",
                                                [t(f"{ns}kv"), t(f"{ns}score")],
                                                [t(f"{ns}kv_state")]),
        # norm + rope + 落缓存一体化；rope 后存储，decode 侧无需重算位置
        _KernelLayer(f"{ns}compress_norm_rope_store{suffix}", "compress_norm_rope_store",
                                                        [t(f"{ns}kv"), t(f"{ns}score")],
                                                        [t(f"{ns}kv_o")],
                                                        attrs={}),
        # 主压缩算子：按 compressor_type 聚合出 compressed_kv（每 ratio 个 token 一块）
        _KernelLayer(f"{ns}compressor{suffix}", "compressor",
                                [t(f"{ns}kv_o")], [t(f"{ns}compressed_kv")],
                                attrs={"op_type": compressor_type}),
        # 压缩块前缀和位置索引：把压缩块映射回原始 token 位置
        _KernelLayer(f"{ns}csum{suffix}", "csum",
                                [t(f"{ns}compressed_kv")], [t(f"{ns}csum")],
                                attrs={"op_type": "csum", "ratio": ratio}),
    ]
    out_post = [t(f"{ns}kv_o"), t(f"{ns}kv_o")]
    return layers, out_post
