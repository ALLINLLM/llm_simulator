from helpers import build_graph
from llmsim.graph.infershape import (
    compute_flops_graph, infer_shapes, memory_traffic_graph, run_validation,
)
from llmsim.model.metadata import ModelMeta, extract_model_meta


def meta():
    return ModelMeta(architecture="XForCausalLM", model_type="x",
                     num_hidden_layers=1, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=4, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)


def test_dense_tp1():
    g = build_graph(meta(), tp_size=1)
    issues = infer_shapes(g, batch=2, seq=64)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensor("x_embed").shape == [2, 64, 128]
    assert g.tensor("qkv").shape == [2, 64, (8 + 2 * 4) * 16]
    assert g.tensor("ctx").shape == [2, 64, 8 * 16]
    # lm_head 前的 index_array 做 last-token gather：logits/probs 仅采样位置
    assert g.tensor("y_n_index_array").shape == [2, 1, 128]
    assert g.tensor("logits").shape == [2, 1, 1000]
    assert g.tensor("probs").shape == [2, 1, 1000]


def test_dense_fused_attention_shapes():
    g = build_graph(meta(), tp_size=1)
    issues = infer_shapes(g, batch=2, seq=64)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensors["ctx"].shape == [2, 64, 8 * 16]        # n_heads_pc * head_dim
    assert g.tensors["gateup_out"].shape == [2, 64, 1024]   # 2*intermediate
    assert g.tensors["act"].shape == [2, 64, 512]           # intermediate (half)


def test_dense_tp2_split():
    g = build_graph(meta(), tp_size=2)
    infer_shapes(g, batch=1, seq=4)
    # tp=2 时张量 shape 为每卡口径（全宽 = shape * tp）；数据重聚由
    # *_allreduce 通信算子承托（attrs 记录 world_size）
    assert g.tensor("qkv").shape == [1, 4, (8 + 2 * 4) * 16 // 2]
    assert g.tensor("ctx").shape == [1, 4, 8 * 16 // 2]
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    # qkv_proj attrs 记录全量头数（每卡切分体现在张量 shape 上）
    assert qkv.attrs["num_attention_heads"] == 8
    assert qkv.attrs["num_key_value_heads"] == 4
    attn = next(o for o in g.operators if o.op_type == "attn")
    # attention attrs 为每卡口径
    assert attn.attrs["num_heads"] == 4            # 8 // tp
    assert attn.attrs["num_kv_heads"] == 2         # 4 // tp
    ar = next(o for o in g.operators if o.op_type == "allreduce" and "o_proj" in o.name)
    assert ar.attrs["world_size"] == 2


def test_validation_catches_bad_input():
    g = build_graph(meta(), tp_size=1)
    infer_shapes(g)
    g.tensor("qkv").shape = [1, 4, 3]
    issues = run_validation(g)
    assert len([i for i in issues if i.level == "error"]) >= 1


def test_registry_keyed_by_ops_dtype():
    from llmsim.model.operators.base_operator import _op_registry
    assert {"matmul", "bmm", "attention", "moe", "norm", "activation",
            "io", "rope"} <= set(_op_registry.all())


def test_infershape_structure_via_op_classes():
    g = build_graph(meta(), tp_size=1)
    issues = infer_shapes(g, batch=2, seq=64)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensors["qkv"].shape == [2, 64, (8 + 2 * 4) * 16]
    assert g.tensors["ctx"].shape == [2, 64, 8 * 16]


def test_compute_flops_and_memory_traffic_run():
    g = build_graph(meta(), tp_size=1)
    infer_shapes(g, batch=2, seq=64)
    assert compute_flops_graph(g, tokens=64) > 0
    assert memory_traffic_graph(g) > 0
    assert memory_traffic_graph(g, batch=2, seq=64, kv_len=128) > 0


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


def test_deepseek_infershape_no_errors():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m, tp_size=2)
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    # 折叠 spec 以 expand=True 构建（_l{li} 后缀）+ num_layers 计数：
    # dense 前缀 = _l0，稀疏 moe 组 = _l1
    assert g.tensors["q_latent_l0"].shape == [2, 64, 1536]
    assert g.tensors["q_latent_l1"].shape == [2, 64, 1536]
    assert g.tensors["ctx_l1"].shape[0:2] == [2, 64]


def test_deepseek_v4_infershape_no_errors():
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
    g = build_graph(m, tp_size=2)
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    assert g.tensors["csum_compressed_sparse_attention"].shape[0:2] == [2, 16]
