import pytest

from helpers import spec_stats
from llmsim.model.metadata import dtype_from_config, extract_model_meta

LLAMA = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32,
    "num_key_value_heads": 8, "intermediate_size": 11008,
    "vocab_size": 32000, "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16", "head_dim": 128,
}


def test_basic_meta():
    m = extract_model_meta(LLAMA)
    assert m.architecture == "LlamaForCausalLM"
    assert m.num_hidden_layers == 32 and m.num_key_value_heads == 8
    assert m.head_dim == 128 and m.dtype == "bf16" and not m.is_moe
    assert m.model_profile_cls is not None


def test_gqa_head_dim_fallback():
    cfg = dict(LLAMA); cfg.pop("head_dim"); cfg.pop("num_key_value_heads")
    m = extract_model_meta(cfg)
    assert m.num_key_value_heads == 32 and m.head_dim == 4096 // 32


def test_missing_required_raises():
    with pytest.raises(ValueError):
        extract_model_meta({"model_type": "llama"})


def test_moe_meta():
    cfg = dict(LLAMA)
    cfg.update({"num_local_experts": 8, "num_experts_per_tok": 2,
                "moe_intermediate_size": 1408, "num_shared_experts": 0})
    m = extract_model_meta(cfg)
    assert m.is_moe and m.num_experts == 8 and m.num_experts_per_tok == 2


def test_quant_dtype():
    assert dtype_from_config({"quantization_config": {"quant_method": "awq"}}) == "int4"
    assert dtype_from_config({"torch_dtype": "float16"}) == "fp16"
    assert dtype_from_config({"quantization_config": {"quant_method": "fp8"}}) == "fp8"
    assert dtype_from_config({}) == "bf16"


def test_params_dense_sanity():
    assert 5.5e9 < spec_stats(extract_model_meta(LLAMA)).total_params < 6.9e9


def test_params_moe_less_than_dense_and_active_less():
    dense = spec_stats(extract_model_meta(LLAMA))
    moe_cfg = dict(LLAMA)
    moe_cfg.update({"num_local_experts": 2, "num_experts_per_tok": 2,
                    "moe_intermediate_size": 11008 // 4})
    moe = spec_stats(extract_model_meta(moe_cfg))
    assert moe.total_params < dense.total_params
    assert moe.active_excl_embed < moe.total_params
