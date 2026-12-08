# tests/test_deepseek_v3.py（在 Task 9 的 test_deepseek_layers.py 之外新建，聚焦 kv/bytes）
import pytest

from helpers import make_profile, spec_stats
from llmsim.model.metadata import extract_model_meta

V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3, "num_nextn_predict_layers": 1,
    "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64, "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}


def test_v3_kv_cache_uses_latent():
    m = extract_model_meta(V3)
    prof = make_profile(m)
    assert prof.kv_bytes_per_token(m, "fp8", tp=1, pp=1) == pytest.approx((512 + 64) * 61 * 1.0)


def test_v3_fp8_total_below_bf16_equivalent():
    ws = spec_stats(extract_model_meta(V3))
    all_bf16 = sum(c.params * 2.0 + c.scale_bytes for c in ws.components)
    assert ws.total_bytes < all_bf16


def test_v3_mtp_excluded_from_main():
    ws = spec_stats(extract_model_meta(V3))
    assert ws.main_params == sum(c.params for c in ws.components if c.name != "mtp")
    assert ws.total_params > ws.main_params
