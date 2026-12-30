"""V4 滑窗、CSA/HCA 压缩缓存、稀疏 Attention 及分组低秩输出投影。"""
from ..attention import AttentionLayer, RopeLayer
from ..compress_layer import compress_layer
from ..core import NormLayer, _KernelLayer
from ..linear import ColumnParallelLinearLayer, ReplicateLinearLayer, RowParallelLinearLayer
from .indexer import v4_indexer
from .weights import make_weight


def _query_and_window(meta, parallel, suffix, t, position):
    h, hd, nh = meta.hidden_size, meta.head_dim, meta.num_attention_heads
    ql = meta.q_lora_rank or 0
    qr = meta.qk_rope_head_dim or 0
    mpe = meta.max_position_embeddings
    pre_layers = [
        ReplicateLinearLayer(f"mla_qkv_{suffix}", [t("x_mhc_input_norm")], [t("mla_qkv")],
                            op_type="matmul",
                            weight=make_weight(meta, f"mla_qkv_{suffix}.weight", [ql+hd, h], "mla"),
                            parallel=None, attrs_extra={}),
        NormLayer(f"mla_qkv_norm_{suffix}", [t("mla_qkv")], [t("mla_qkv_norm")], hidden=ql+hd,
                                          wkind="mla"),

        # split int q, kvn, kvr
        _KernelLayer(f"q_split{suffix}", "split",
                        [t("mla_qkv_norm")], [t("mla_q"), t("mla_kvn"), t("mla_kvr")],
                        attrs={"axis":-1, "split_ratio":[ql/qr, hd/qr-1, 1]}),
        ColumnParallelLinearLayer(f"mla_q_{suffix}", [t("mla_q")], [t("mla_q_mh")],
                        op_type="matmul",
                        weight=make_weight(meta, f"mla_q_{suffix}.weight", [nh*hd, ql], "mla"),
                        parallel=parallel, attention_projection=True, attrs_extra={}),
    ]

    swa_kv_preprocess_layers = [
        # q norm
        NormLayer(f"mla_q_norm{suffix}", [t("mla_q_mh")], [t("mla_q_mh_norm")], hidden=0,
                                                  wkind="mla"),
        # split int q, kvn, kvr
        _KernelLayer(f"mla_q_norm_split{suffix}", "split",
                        [t("mla_q_mh_norm")], [t("mla_q_mh_normn"), t("mla_q_mh_normr")],
                        attrs={"axis":-1, "split_ratio":[hd/qr-1, 1]}),
        # rope
        RopeLayer(f"mla_swa_rotary{suffix}",
                    [position, t("mla_q_mh_normr"), t("mla_kvr")], [t("mla_q_mh_normr_o"), t("mla_kvr_o")],
                    head_dim=meta.head_dim, max_position_embeddings=mpe, rotary_dim=qr),
        _KernelLayer(f"concat_q{suffix}", "concat",
                        [t("mla_q_mh_normn"), t("mla_q_mh_normr_o")], [t("q_3d")],
                        attrs={"axis":[2]}),
        _KernelLayer(f"swa_concat_k{suffix}", "concat",
                        [t("mla_kvn"), t("mla_kvr_o")],[t("swa_k")],
                        attrs={"axis":[2]}),
        _KernelLayer(f"compute_swa_indice{suffix}", "topk",
                                                 [t("swa_k")], [t("swa_k_value"), t("swa_k_indice")],
                                                 attrs={"topk":meta.sliding_window})

    ]
    return pre_layers + swa_kv_preprocess_layers


def _compressed_inputs(meta, suffix, t, position, layer_type):
    if layer_type == 'sliding_attention':
        return [], [], [], 1
    csa = layer_type == 'compressed_sparse_attention'
    ratio = meta.compress_rates.get(layer_type, 4 if csa else 128)
    kind = 'compressor_csa' if csa else 'compressor_hca'
    layers, indices = v4_indexer(meta, suffix, t, position, ratio) if csa else ([], [])
    dims = [(4 if csa else 2) * meta.head_dim, meta.hidden_size]
    layers.append(ReplicateLinearLayer(f'compress_score_{suffix}', [t('x_mhc_input_norm')], [t('compress_score')],
                                       op_type='matmul', weight=make_weight(meta, f'compress_score_{suffix}.weight',
                                                                           dims, kind)))
    compressed, cache = compress_layer(meta, suffix, t, [t('compress_score')], compressor_type=kind, ratio=ratio)
    return layers + compressed, cache, indices, ratio


def sparse_attention(meta, parallel, suffix, t, position, layer_type):
    h, hd, nh = meta.hidden_size, meta.head_dim, meta.num_attention_heads
    nkv = meta.num_key_value_heads
    layers = _query_and_window(meta, parallel, suffix, t, position)
    extra, cache, indices, ratio = _compressed_inputs(meta, suffix, t, position, layer_type)
    group = meta.o_groups or 1
    attn_tp = parallel.attention_tp_size
    if group % attn_tp or nh % group:
        raise ValueError(f"V4 分组投影要求 Q 头数 {nh} 可被组数 {group} 整除，组数可被 Attention TP {attn_tp} 整除")
    local_group = group // attn_tp
    ol= meta.o_lora_rank or 0
    kv_types = {1:"window",2:"window", 5:"ratio",6:"ratio"} if cache else {1:"window",2:"window"}
    mla_attrs={'num_heads':nh, "num_kv_heads": nkv, 'window':meta.sliding_window,'ratio':ratio,
               "kv_types":kv_types, "cache_value_dim":hd}
    if layer_type == "compressed_sparse_attention":
        mla_attrs["index_topk"] = meta.index_topk

    attn_layers = [
        AttentionLayer(f"sparse_mla{suffix}",
                       [t("q_3d"), t("swa_k"), t("swa_k"), t("swa_k_value"), t("swa_k_indice")] + cache + indices,
                       [t("ctx")],
                        impl="sparse_mla", head_dim=hd,
                        parallel=parallel,
                        **mla_attrs),
        _KernelLayer(f"reshape_ctx{suffix}", "reshape",
                                        [t("ctx")], [t("ctx_reshape")],
                                        attrs={"axis":[[2]], "shapes":[[local_group, -1]]}),
        _KernelLayer(f"transpose_ctx_reshape{suffix}", "transpose",
                                                [t("ctx_reshape")], [t("ctx_reshapet")],
                                                attrs={"permute":[2,0,1,3]}),
        # 分组输出投影：ctx 先按 o_groups 分组 reshape，组内 bmm 降到低秩 ol，
        # 再经 o_proj（[h, group*ol]）回 hidden；组数按 Attention TP 折减
        ColumnParallelLinearLayer(f"grouped_o_a{suffix}", [t("ctx_reshapet")], [t("o_latent")],
                                  op_type="bmm", attention_projection=True,
                                  weight=make_weight(meta, f"grouped_o_a{suffix}.weight",
                                            [group, ol, nh // group * hd], "attention"),
                                  parallel=parallel),
        _KernelLayer(f"transpose_grouped_o_a{suffix}", "transpose",
                                                        [t("o_latent")], [t("o_latentt")],
                                                        attrs={"permute":[1,2,0,3]}),
        _KernelLayer(f"transpose_grouped_o_a_reshape{suffix}", "reshape",
                                                [t("o_latentt")], [t("o_latentt_reshape")],
                                                attrs={"axis":[[2,3]], "shapes":[[-1]]}),
        RowParallelLinearLayer(f"o_proj{suffix}", [t("o_latentt_reshape")], [t("attn_out")],
                    op_type="matmul",
                    weight=make_weight(meta, f"o_proj{suffix}.weight", [h, group*ol], "attention"),
                    parallel=parallel, attention_projection=True,
                    attrs_extra={"hidden": h}),
    ]
    return layers + extra + attn_layers
