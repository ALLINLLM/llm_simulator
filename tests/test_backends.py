import pytest
from llmsim.backends import list_backend_names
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


def test_hardware_defaults_and_link_override():
    from llmsim.backends import HardwareConfig
    hw = HardwareConfig.from_dict({'cpu': {'us_per_token_cpu': 3}})
    assert hw.backend == 'h200' and hw.cpu.sched_cost_us_per_step == 50
    assert hw.cpu.us_per_token_cpu == 3 and HardwareConfig().cpu.us_per_token_cpu == 1
    assert hw.link_bandwidth(get_gpu('b300')) == 1800
    assert HardwareConfig(interconnect_bw_gbps=123).link_bandwidth(get_gpu('b300')) == 123
    with pytest.raises(ValueError, match='topology'):
        HardwareConfig(topology='unknown')
    with pytest.raises(ValueError, match='interconnect'):
        HardwareConfig(interconnect_bw_gbps=-1)


def test_custom_catalog_requires_backends(tmp_path):
    path = tmp_path / 'catalog.yaml'
    path.write_text('devices: {}')
    with pytest.raises(ValueError, match='backends'):
        load_gpu_catalog(path)


@pytest.mark.parametrize('key, value', [('num_sched_cores', 0), ('us_per_token_cpu', -1),
                                       ('sched_cost_us_per_step', float('inf'))])
def test_invalid_cpu_settings(key, value):
    with pytest.raises(ValueError):
        load_cpu_overhead(cpu={key: value})


@pytest.mark.parametrize('data', ['hbm_utilization: 0', 'link_latency_us: -1', 'per_backend: {GPU: 2}',
                                  'pp: {util_penalty: 0.9}'])
def test_invalid_hardware_calibration(tmp_path, data):
    from llmsim.backends import HardwareCalibration
    path = tmp_path / 'hardware.yaml'
    path.write_text(data)
    with pytest.raises(ValueError):
        HardwareCalibration.load(path)
