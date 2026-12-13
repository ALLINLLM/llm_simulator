from .base_layer import _KernelLayer

def compress_layer(meta, suffix, t, in_pre, compressor_type="compressor_csa",
                   ratio=4, ns=""):
    """V4 KV 压缩段：split/save/rope-store + compressor 主算子 + csum 位置索引
    （op_type = compressor_csa | compressor_hca，IoOp passthrough 语义）。

    ns：张量命名空间前缀（indexer 内部压缩链用 "idx_"，避免与层级压缩链
    的同名张量互相覆盖）。"""
    layers = [
        _KernelLayer(f"{ns}compress_split{suffix}", "split",
                                [in_pre[0]], [t(f"{ns}kv"), t(f"{ns}score")],
                                attrs={"axis":-1, "split_ratio":[1, 1]}),
        _KernelLayer(f"{ns}compress_save_state{suffix}", "save_partial_state",
                                                [t(f"{ns}kv"), t(f"{ns}score")],
                                                [t(f"{ns}kv_state")]),
        _KernelLayer(f"{ns}compress_norm_rope_store{suffix}", "compress_norm_rope_store",
                                                        [t(f"{ns}kv"), t(f"{ns}score")],
                                                        [t(f"{ns}kv_o")],
                                                        attrs={}),
        # _KernelLayer(f"{ns}compressor{suffix}", "compressor",
        #                         [t(f"{ns}kv_o")], [t(f"{ns}compressed_kv")],
        #                         attrs={"op_type": compressor_type}),
        # _KernelLayer(f"{ns}csum{suffix}", "csum",
        #                         [t(f"{ns}compressed_kv")], [t(f"{ns}csum")],
        #                         attrs={"op_type": "csum", "ratio": ratio}),
    ]
    out_post = [t(f"{ns}kv_o"), t(f"{ns}kv_o")]
    return layers, out_post
