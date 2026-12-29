from helpers import make_profile, spec_stats
from llmsim.model.metadata import DTYPE_BYTES
from llmsim.model.layers import WeightSpec
from llmsim.model.metadata import extract_model_meta
from llmsim.model.structure import dump_spec_json, layer_dtype_summary
from llmsim.model.statistics import WeightStats

CFG = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 8,
    "num_key_value_heads": 8, "vocab_size": 1000, "intermediate_size": 256,
    "moe_intermediate_size": 64, "n_routed_experts": 8, "num_experts_per_tok": 2,
    "first_k_dense_replace": 1, "kv_lora_rank": 8, "q_lora_rank": 16,
    "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8,
    "quantization_config": {
        "quant_method": "fp8", "weight_block_size": [128, 128],
        "layer_dtypes": {"attention": "bf16", "experts": "fp8_e4m3",
                         "embed": "bf16", "lm_head": "fp16"},
    },
}

def test_layer_dtypes_parsed():
    m = extract_model_meta(CFG)
    assert m.quant.layer_dtypes.get("experts") == "fp8_e4m3"

def test_mixed_dtype_bytes_per_component():
    m = extract_model_meta(CFG)
    ws: WeightStats = spec_stats(m)
    by_name = {c.name: c for c in ws.components}
    assert by_name["embed"].dtype == "bf16"
    assert by_name["lm_head"].dtype == "fp16"
    assert by_name["routed_experts"].dtype == "fp8_e4m3"
    assert by_name["mla"].dtype == "bf16"            # attention → layer_dtypes
    # fp8 块量化有 scale 附加：权重字节 > 纯 params*1.0
    assert by_name["routed_experts"].bytes > by_name["routed_experts"].params * 1.0

def test_default_without_layer_dtypes_unchanged():
    cfg = {k: v for k, v in CFG.items()}
    cfg["quantization_config"] = {"quant_method": "fp8"}
    m = extract_model_meta(cfg)
    by_name = {c.name: c for c in spec_stats(m).components}
    assert by_name["mla"].dtype.startswith("fp8")
    assert by_name["embed"].dtype == "bf16"
    assert by_name["lm_head"].dtype == "bf16"

def test_weight_spec_dtype_resolution():
    w = WeightSpec(name="experts.weight", dims=[640, 64])
    w.dtype = "fp8_e4m3"
    assert abs(w.bytes() - 640 * 64 * 1.0) < 1e-9

def test_expert_bytes_respect_component_dtype():
    # expert_share 方法已删除；等价断言：expert 组件按权威 dtype（fp8_e4m3，
    # 1 byte/param + scale 开销）计字节，不被 bf16 化（2 byte/param）
    m = extract_model_meta(CFG)
    ws = spec_stats(m)
    routed = next(c for c in ws.components if c.name == "routed_experts")
    assert routed.dtype == "fp8_e4m3" and routed.explicit_dtype
    e = sum(c.bytes for c in ws.components if "expert" in c.name)
    ep = sum(c.params for c in ws.components if "expert" in c.name)
    assert abs(e - (ep * 1.0 + routed.scale_bytes)) < 1e-6
    assert e < ep * 2.0

def test_dump_spec_json_has_layer_dtypes():
    m = extract_model_meta(CFG)
    g = make_profile(m, tp_size=1).graph
    summary = layer_dtype_summary(g.spec)
    assert any(".w13.weight" in k for k in summary)
    assert summary["embed.weight"] == "bf16"
    assert summary["lm_head.weight"] == "fp16"
    d = dump_spec_json(g.spec, num_layers=g.num_layers)
    assert d["dtypes"] == summary


def test_bytes_with_quant_respects_pinned_bf16():
    m = extract_model_meta(CFG)
    ws = spec_stats(m)
    total = ws.bytes_with_quant("fp8")
    expected = 0.0
    for c in ws.components:
        dt = c.dtype if (c.fixed_dtype or c.explicit_dtype or c.dtype != "bf16") else "fp8"
        expected += c.params * DTYPE_BYTES[dt] + c.scale_bytes
    assert abs(total - expected) < 1e-6
    mla = next(c for c in ws.components if c.name == "mla")
    assert mla.explicit_dtype is True and mla.dtype == "bf16"


def test_v3_expert_dtype_authoritative_on_default_path():
    cfg = {k: v for k, v in CFG.items()}
    cfg["quantization_config"] = {"quant_method": "bf16", "expert_dtype": "fp4"}
    m = extract_model_meta(cfg)
    ws = spec_stats(m)
    routed = next(c for c in ws.components if c.name == "routed_experts")
    assert routed.dtype == "fp4"
    assert routed.explicit_dtype is True
    total_fp8 = ws.bytes_with_quant("fp8")
    total = ws.bytes_with_quant("bf16")
    assert abs(total - total_fp8) > 0      # experts 以 fp4 计，不随运行时 quant 重算
    assert abs(ws.total_bytes - total) < 1e-6
