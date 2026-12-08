import pytest

from helpers import build_graph
from llmsim.graph.infershape import infer_shapes
from llmsim.model.metadata import extract_model_meta

V3 = {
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

V32 = dict(V3, model_type="deepseek_v32", index_topk=512, index_n_heads=64,
           index_head_dim=128)

V4 = {
    "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
    "num_hidden_layers": 4, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
    "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
    "num_experts_per_tok": 6, "q_lora_rank": 1536, "index_topk": 512,
    "index_n_heads": 64, "index_head_dim": 128, "o_groups": 16,
    "o_lora_rank": 1024, "hc_mult": 4, "compress_rates": {
        "compressed_sparse_attention": 4, "heavily_compressed_attention": 128},
}


@pytest.mark.parametrize("cfg", [V3, V32, V4])
def test_all_ops_infershape_zero_issues(cfg):
    m = extract_model_meta(cfg)
    g = build_graph(m, tp_size=2, expand=True)
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    assert [i for i in issues if i.level == "warn"] == []


def test_v32_profile_selected():
    from helpers import make_profile
    m = extract_model_meta(V32)
    prof = make_profile(m)
    assert m.arch_family == "deepseek_v32"
    assert type(prof).__name__ == "V32Profile"
