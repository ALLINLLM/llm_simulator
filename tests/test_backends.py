import pytest
from llmsim.backends import GPU_CATALOG, list_backend_names
from llmsim.backends.catalog import load_gpu_catalog, get_gpu, load_cpu_overhead

def test_presets_present():
    names = set(list_backend_names())
    assert {"910b", "h20", "h200", "b200"} <= names

def test_gpu_spec_fields():
    g = get_gpu("h200")
    assert g.vram_per_card_gb == 141.0
    assert g.mem_bw_gbps > 0 and g.tflops_bf16 > 0

def test_effective_tflops():
    g = get_gpu("h200")
    assert g.effective_tflops("bf16") == pytest.approx(g.tflops_bf16)
    assert g.effective_tflops("fp8") == pytest.approx(g.tflops_bf16 * g.tflops_fp8_mult)
    assert g.effective_tflops("int4") == pytest.approx(g.tflops_bf16 * g.tflops_int8_mult)

def test_custom_yaml_overrides(tmp_path):
    p = tmp_path / "gpu.yaml"
    p.write_text("backends:\n  custom: {tflops_bf16: 100, tflops_fp16: 100, "
                 "mem_bw_gbps: 3000, vram_per_card_gb: 80, interconnect_bw_gbps: 400}\n")
    cat = load_gpu_catalog(p)
    assert get_gpu("custom", cat).tflops_bf16 == 100

def test_missing_gpu_raises():
    with pytest.raises(ValueError):
        get_gpu("nope-gpu")

def test_cpu_overhead_defaults():
    cpu = load_cpu_overhead()
    assert cpu.num_sched_cores == 8
    assert cpu.sched_step_seconds() == 50.0 / 1e6
    assert cpu.per_token_cpu_seconds() == 1.0 / 1e6
