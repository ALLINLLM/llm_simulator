from .base_layer import _KernelLayer

def compress_layer(meta, suffix, t, in_pre):
    layers = [
        _KernelLayer(f"compress_split{suffix}", "split",
                                [in_pre[0]], [t("kv"), t("score")],
                                attrs={"axis":-1, "split_ratio":[1, 1]}),
        _KernelLayer(f"compress_save_state{suffix}", "save_partial_state",
                                                [t("kv"), t("score")],[t("kv_state")]),
        _KernelLayer(f"compress_norm_rope_store{suffix}", "compress_norm_rope_store",
                                                        [t("kv"), t("score")],
                                                        [t("kv_o")], 
                                                        attrs={}),
    ]
    out_post = [t("kv_o"), t("kv_o")]
    return layers, out_post