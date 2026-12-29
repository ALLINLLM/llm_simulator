import pytest
from llmsim.model.metadata import QuantSpec, DTYPE_BYTES
from llmsim.model.statistics import WeightComponent, WeightStats

FP8_CFG = {
    "quantization_config": {
        "quant_method": "fp8", "fmt": "e4m3",
        "weight_block_size": [128, 128], "scale_fmt": "ue8m0",
        "modules_to_not_convert": ["lm_head"],
    },
}

def test_quant_spec_from_fp8_config():
    q = QuantSpec.from_config(FP8_CFG)
    assert q.method == "fp8"
    assert q.block == (128, 128)
    assert q.scale_bytes == 1.0
    assert q.excluded == ("lm_head",)

def test_quant_spec_defaults_bf16():
    assert QuantSpec.from_config({}).method == "bf16"
    assert QuantSpec.from_config({"quantization_config": {"quant_method": "awq"}}).method == "int4"

@pytest.mark.parametrize('dtype', ['fp8', 'fp8_e4m3', 'fp8_e5m2'])
@pytest.mark.parametrize('fmt', ['ue8m0', 'fp32'])
def test_bytes_for_includes_block_scale(dtype, fmt):
    q = QuantSpec.from_config({'quantization_config': {**FP8_CFG['quantization_config'], 'scale_fmt': fmt}})
    assert q.scale_dtype_for(dtype) == 'fp32'
    assert q.bytes_for(128 * 128, dtype) == 128 * 128 + 4
    assert q.bytes_for(128 * 128 + 1, dtype) == 128 * 128 + 1 + 8

def test_bytes_for_fp4_expert():
    q = QuantSpec.from_config({})
    # MXFP4: 0.5 byte/param + one ue8m0 scale per 32 params
    assert q.bytes_for(32, "fp4") == pytest.approx(32 * 0.5 + 1.0)

def test_weight_stats_dual_scope():
    comps = [
        WeightComponent("embed", 100, "bf16", 200.0, active_params=100, fixed_dtype=True),
        WeightComponent("experts", 1000, "fp8", 1008.0, scale_bytes=8.0, active_params=100),
        WeightComponent("mtp", 50, "fp8", 50.0, active_params=50),
    ]
    s = WeightStats.build(comps, mtp_names=("mtp",), embed_params=100)
    assert s.total_params == 1150
    assert s.main_params == 1100
    assert s.total_bytes == pytest.approx(1258.0)
    assert s.scale_overhead_bytes == pytest.approx(8.0)
    assert s.active_incl_embed == 250
    assert s.active_excl_embed == 150
    assert s.bytes_with_quant("fp8") == pytest.approx(200 + 1000 + 8 + 50)  # embed stays bf16

def test_dtype_bytes_table():
    assert DTYPE_BYTES["fp8"] == 1.0 and DTYPE_BYTES["bf16"] == 2.0

def test_fp8_e4m3_e5m2_names():
    assert DTYPE_BYTES["fp8_e4m3"] == 1.0
    assert DTYPE_BYTES["fp8_e5m2"] == 1.0

def test_fp8_exp_type_parsing():
    q = QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8", "fp8_exp_type": "e5m2"}})
    assert q.method == "fp8"
    assert q.exp_type == "e5m2"
    assert q.effective_dtype() == "fp8_e5m2"

def test_fp8_exp_type_fallback_fmt():
    q = QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}})
    assert q.exp_type == "e4m3"

def test_fp8_exp_type_default():
    assert QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8"}}).exp_type == "e4m3"

def test_invalid_block_falls_back_none():
    q = QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8", "weight_block_size": [0, 128]}})
    assert q.block is None
    q2 = QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8", "weight_block_size": [-4, -4]}})
    assert q2.block is None


def test_model_quantization_owns_spec_and_dtype_table():
    from llmsim.model.metadata import dtypes, quant, ModelMeta
    assert quant.QuantSpec is QuantSpec
    assert dtypes.DTYPE_BYTES is DTYPE_BYTES
    assert ModelMeta.__dataclass_fields__['quant'].default_factory is QuantSpec
    assert 'int4' in dtypes.BLOCKED_DTYPES and 'int4' not in dtypes.ACTIVATION_QUANT_DTYPES
