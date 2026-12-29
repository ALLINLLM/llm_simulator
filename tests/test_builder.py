from helpers import build_graph
from llmsim.model.structure import ModelSpec
from llmsim.model.metadata import ModelMeta, extract_model_meta


def dense_meta():
    return ModelMeta(architecture="LlamaForCausalLM", model_type="llama",
                     num_hidden_layers=2, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=8, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)


def moe_meta():
    m = dense_meta()
    m.num_experts = 8
    m.num_experts_per_tok = 2
    m.moe_intermediate_size = 256
    return m


def test_compact_dense_structure():
    g = build_graph(dense_meta(), tp_size=1, expand=False)
    assert isinstance(g.spec, ModelSpec)
    assert len(g.spec.decode_layers) == 1
    assert g.spec.decode_layers[0].layer_type == "dense"
    types = [o.op_type for o in g.spec.operators]
    names = [o.name for o in g.spec.operators]
    assert types[0] == "embedding"
    assert types[-1] == "softmax"
    assert [o for o in g.operators if o.layer == "lm_head" and o.op_type == "lm_head"]
    for t in ["qkv_proj", "o_proj", "attn", "gateup_proj", "silu_mul", "down_proj"]:
        assert t in types
    assert "residual_add" not in types           # 残差经 norm_post 双输出承载
    layer0 = [o for o in g.operators if o.layer == "layer0"]
    assert layer0 and layer0[0].attrs.get("num_layers") == 2
    assert ("norm_pre_norm" in names and "layer0_qkv_matmul" in names
            and "layer0_down_matmul" in names)
    qkv = next(o for o in g.spec.operators if o.op_type == "qkv_proj")
    assert qkv.attrs["num_attention_heads"] == 8 and qkv.attrs["num_key_value_heads"] == 8
    # 层内切分口径承载于子层 parallel_spec（旧 attrs["tp"] 已删除）
    sub = {s.name: s for s in g.spec.decode_layers[0].sub_layers}
    assert sub["layer0_qkv"].parallel_spec.mode == "column"
    assert sub["layer0_o_proj"].parallel_spec.mode == "row"


def test_fused_dense_attention_and_gateup():
    g = build_graph(dense_meta(), tp_size=1, expand=False)
    types = [o.op_type for o in g.operators]
    assert "attn" in types                       # fused SDPA
    assert "attn_reshape" not in types
    assert "attn_score" not in types and "attn_softmax" not in types and "attn_v" not in types
    assert "gateup_proj" in types and "up_proj" not in types and "gate_proj" not in types
    attn = next(o for o in g.operators if o.op_type == "attn")
    assert attn.inputs == ["q_o", "k_o", "v"] and attn.outputs == ["ctx"]
    gu = next(o for o in g.operators if o.op_type == "gateup_proj")
    assert gu.attrs["weight_dims"][0] == 512 * 2   # 2*intermediate, tp=1
    assert gu.outputs == ["gateup_out"]
    silu = next(o for o in g.operators if o.op_type == "silu_mul")
    assert silu.inputs == ["gateup_out"] and silu.outputs == ["act"]


def test_expand_multi_layer():
    g = build_graph(dense_meta(), expand=True)
    layers = {o.layer for o in g.operators}
    assert "layer0" in layers and "layer1" in layers
    assert g.operators[-1].op_type == "softmax"
    assert g.operators[0].op_type == "embedding"
    assert len(g.spec.decode_layers) == 2
    assert [d.name for d in g.spec.decode_layers] == ["layer0", "layer1"]
    assert {o.layer for o in g.spec.operators} >= {"layer0", "layer1", "lm_head", "embed"}


def test_expand_head_after_layers():
    g = build_graph(dense_meta(), expand=True)
    idx_qkv = next(i for i, o in enumerate(g.operators) if o.op_type == "qkv_proj")
    idx_head = next(i for i, o in enumerate(g.operators) if o.op_type == "lm_head")
    idx_soft = next(i for i, o in enumerate(g.operators) if o.op_type == "softmax")
    assert idx_qkv < idx_head < idx_soft


def test_expand_serial_tensors():
    g = build_graph(dense_meta(), tp_size=1, expand=True)
    by_name = {o.name: o for o in g.operators}
    assert by_name["norm_pre0_norm"].outputs == ["x_pre_l0"]
    # li>0 的 norm_pre 双输入：mlp 尾流 + 上层 norm_post 携带的 attn 残差
    assert by_name["norm_pre1_norm"].inputs[:2] == ["y_mlp_l0", "y_attn_residual_l0"]
    assert by_name["norm_pre1_norm"].outputs == ["x_pre_l1", "x_pre_residual_l1"]
    assert by_name["layer0_qkv_matmul"].inputs[0] == "x_pre_l0"
    assert by_name["layer1_qkv_matmul"].inputs[0] == "x_pre_l1"
    assert by_name["layer0_norm_post_norm"].outputs == ["x_post_l0", "y_attn_residual_l0"]
    assert by_name["layer1_norm_post_norm"].outputs == ["x_post_l1", "y_attn_residual_l1"]
    assert by_name["layer0_down_matmul"].outputs == ["y_mlp_l0"]
    assert by_name["layer1_down_matmul"].outputs == ["y_mlp_l1"]
    norm_final = next(o for o in g.operators
                      if o.op_type == "rmsnorm" and o.layer == "lm_head")
    assert norm_final.inputs[0] == "y_mlp_l1"
    names = {t for o in g.operators for t in o.inputs + o.outputs}
    assert "y_mlp_l0" in names and "y_mlp_l1" in names
    assert "y_mlp" not in names


def test_moe_graph():
    g = build_graph(moe_meta())
    types = [o.op_type for o in g.operators]
    names = [o.name for o in g.operators]
    assert "layer0_moe_router_matmul" in names     # router 是 matmul 语义子层
    assert "moe_gateup" in types and "moe_down" in types
    assert "up_proj" not in types
    assert len([o for o in g.operators if o.op_type == "down_proj"]) == 0
    assert len(g.spec.decode_layers) == 1
    assert g.spec.decode_layers[0].layer_type == "moe"
    assert [d.name for d in g.spec.decode_layers] == ["layer0"]


def test_moe_order_router_gateup_down():
    g = build_graph(moe_meta(), expand=False)
    types = [o.op_type for o in g.operators]
    assert "down_proj" not in types
    idx_router = next(i for i, o in enumerate(g.operators) if o.name == "layer0_moe_router_matmul")
    idx_gateup = next(i for i, o in enumerate(g.operators) if o.op_type == "moe_gateup")
    idx_down = next(i for i, o in enumerate(g.operators) if o.op_type == "moe_down")
    assert idx_router < idx_gateup < idx_down
    assert g.operators[-1].op_type == "softmax"


def test_tp_weight_dims_consistent():
    """tp 切分后 weight_dims 即每卡维度（旧 attrs["out_dim_per_card"] 已删除）。"""
    g = build_graph(dense_meta(), tp_size=2)
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    assert qkv.attrs["weight_dims"][0] == (8 + 8 * 2) * 16 // 2   # column：每卡输出维
    oproj = next(o for o in g.operators if o.op_type == "o_proj")
    assert oproj.attrs["weight_dims"][1] == 128 // 2              # row：每卡输入维


def test_residual_stream_tensors_distinct():
    for m in (dense_meta(), moe_meta()):
        g = build_graph(m, tp_size=1, expand=False)
        embed = next(o for o in g.operators if o.op_type == "embedding")
        norm_final = next(o for o in g.operators if o.op_type == "rmsnorm" and o.layer == "lm_head")
        assert embed.outputs == ["x_embed"]
        assert norm_final.inputs[0] == "y_mlp"
        streams = {t for o in g.operators for t in o.inputs + o.outputs}
        assert {"x_embed", "y_attn_residual", "y_mlp"} <= streams
        assert len({"x_embed", "y_attn_residual", "y_mlp"}) == 3


DEEPSEEK_V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3,
    "num_nextn_predict_layers": 1, "kv_lora_rank": 512, "q_lora_rank": 1536,
    "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}

def test_deepseek_graph_uses_mla_ops():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m)
    types = {o.op_type for o in g.operators}
    assert {"mla_q_a", "mla_q_b", "mla_kv_a", "attn_mla",
            "moe_router", "moe_gateup", "moe_down", "bmm"}.issubset(types)
    assert "qkv_proj" not in types and "mla_kv_b" not in types

def test_deepseek_graph_expand_counts_layers():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m, expand=True)
    assert sum(1 for o in g.operators if o.op_type == "mla_q_a") == m.num_hidden_layers

def test_deepseek_v4_graph_uses_compressor_ops():
    v4 = {
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "num_hidden_layers": 4, "hidden_size": 7168, "num_attention_heads": 128,
        "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
        "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
        "num_experts_per_tok": 6, "q_lora_rank": 1536, "index_topk": 512,
        "index_n_heads": 64, "index_head_dim": 128, "o_groups": 16,
        "o_lora_rank": 1024, "hc_mult": 4, "compress_rates": {
            "compressed_sparse_attention": 4, "heavily_compressed_attention": 128},
    }
    m = extract_model_meta(v4)
    g = build_graph(m)
    types = {o.op_type for o in g.operators}
    assert {"compressor_csa", "compressor_hca", "indexer_topk", "sparse_attn",
            "hc_expand", "hc_collapse", "hash_moe_router"}.issubset(types)


def test_deepseek_spec_mla_and_moe_layers():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m, tp_size=2, expand=False)
    # Task 9 契约：折叠 = mla_dense ×n_dense + mla_moe ×n_sparse + mtp
    assert [(d.layer_type, d.num_layers) for d in g.spec.decode_layers] == \
        [("mla_dense", 3), ("mla_moe", 58), ("mtp", 1)]
    types = [o.op_type for o in g.spec.operators]
    assert {"mla_q_a", "mla_q_b", "mla_kv_a", "attn_mla",
            "moe_router", "moe_gateup", "moe_down", "bmm"}.issubset(types)
    assert g.spec.embed and g.spec.lm_head and not g.spec.decode_layers[0].sub_layers == []


def test_deepseek_expand_layer_specs_one_per_layer():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m, tp_size=1, expand=True)
    expected = ["mla_dense"] * m.first_k_dense_replace \
        + ["mla_moe"] * (m.num_hidden_layers - m.first_k_dense_replace) \
        + ["mtp"] * m.num_nextn_predict_layers
    assert len(g.spec.decode_layers) == len(expected)
    assert all(isinstance(d.sub_layers, list) and d.sub_layers for d in g.spec.decode_layers)
    assert [d.layer_type for d in g.spec.decode_layers] == expected


def test_deepseek_v4_semantic_layers():
    v4 = {
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "num_hidden_layers": 4, "hidden_size": 7168, "num_attention_heads": 128,
        "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
        "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
        "num_experts_per_tok": 6, "q_lora_rank": 1536, "index_topk": 512,
        "index_n_heads": 64, "index_head_dim": 128, "o_groups": 16,
        "o_lora_rank": 1024, "hc_mult": 4, "compress_rates": {
            "compressed_sparse_attention": 4, "heavily_compressed_attention": 128},
    }
    m = extract_model_meta(v4)
    g = build_graph(m, tp_size=1, expand=False)
    # 本例各注意力类型只有一种 MLP，仍保留三个块。
    assert len(g.spec.decode_layers) == len(set(zip(m.layer_types, m.mlp_layer_types))) == 3
    types = {o.op_type for o in g.spec.operators}
    assert {"compressor_csa", "compressor_hca", "indexer_topk", "sparse_attn",
            "hc_expand", "hc_collapse", "hash_moe_router"}.issubset(types)
    assert all(d.layer_type for d in g.spec.decode_layers)

    # 自定义调度：相同注意力的非连续组合可以合并，不同路由必须有独立的图和权重名。
    v4.update(layer_types=['sliding_attention'] * 4, mlp_layer_types=['moe', 'hash_moe', 'moe', 'moe'])
    g = build_graph(extract_model_meta(v4))
    blocks = g.spec.decode_layers
    assert [b.num_layers for b in blocks] == [3, 1]
    assert [any(op.op_type == 'hash_moe_router' for op in b.operators) for b in blocks] == [False, True]
    assert len({b.name for b in blocks}) == 2
    names = [op.name for op in g.operators]
    outputs = [name for op in g.operators for name in op.outputs]
    weights = [w.name for w in g.spec.weight_specs()]
    for items in (names, outputs, weights):
        assert len(items) == len(set(items))
