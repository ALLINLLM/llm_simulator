from helpers import spec_stats
from llmsim.model.metadata import extract_model_meta
from llmsim.model.models import get_profile

R1 = {
    "architectures": ["DeepseekR1"], "model_type": "deepseek_r1",
    "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
    "vocab_size": 128, "intermediate_size": 128, "kv_lora_rank": 8,
    "q_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4,
    "v_head_dim": 8, "n_routed_experts": 4, "first_k_dense_replace": 0,
}


def test_r1_routes_to_v3_profile():
    assert get_profile(R1).family == "deepseek_v3"


def test_r1_flash_routes_to_v3_profile():
    assert get_profile({"model_type": "deepseek_r1_flash",
                        "architectures": ["DeepseekR1Flash"]}).family == "deepseek_v3"


def test_r1_extract_meta_reasoning_type():
    m = extract_model_meta(R1)
    assert m.reasoning_type == "r1" and m.arch_family == "deepseek_v3"
    assert spec_stats(m).total_params > 0


def test_r1_flash_reasoning_type_inferred():
    m = extract_model_meta(dict(R1, model_type="deepseek_r1_flash"))
    assert m.reasoning_type == "r1_flash" and m.arch_family == "deepseek_v3"


def test_boolean_reasoning_true_ignored_and_inferred():
    assert extract_model_meta(dict(R1, reasoning=True)).reasoning_type == "r1"
