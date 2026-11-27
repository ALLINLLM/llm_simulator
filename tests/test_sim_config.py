import pytest
from llmsim.sim.config import (
    FrameworkConfig, SimConfig, InferConfig, framework_from_dict, sim_config_from_dict,
)

def test_framework_basic():
    fw = FrameworkConfig()
    assert fw.framework == "vllm"
    assert fw.chunked_prefill.enabled is True

def test_framework_from_dict():
    d = {"name": "sglang", "tp_size": 2, "pp_size": 1,
         "chunked_prefill": {"enabled": True, "chunk_size_tokens": 1024},
         "batch": {"num_requests": 50, "max_num_seqs": 32},
         "spec_decode": {"enabled": True, "num_spec_tokens": 5, "draft_hit_rate": 0.9},
         "prefix_caching": {"enabled": True, "prefix_hit_ratio": 0.3},
         "quant": "fp8"}
    fw = framework_from_dict(d)
    assert fw.framework == "sglang"
    assert fw.tp_size == 2
    assert fw.chunked_prefill.chunk_size_tokens == 1024
    assert fw.batch.num_requests == 50
    assert fw.spec_decode.num_spec_tokens == 5
    assert fw.prefix_caching.prefix_hit_ratio == 0.3
    assert fw.quant == "fp8"

def test_sim_config_from_dict():
    d = {"backend": "h200",
         "cpu": {"num_sched_cores": 16, "sched_cost_us_per_step": 20, "us_per_token_cpu": 2.0},
         "framework": {"name": "vllm"},
         "infer": {"input_tokens": 128, "output_tokens": 64}}
    sc = sim_config_from_dict(d)
    assert sc.backend_name == "h200"
    assert sc.cpu.num_sched_cores == 16
    assert sc.infer.output_tokens == 64

def test_invalid_framework_raises():
    with pytest.raises(ValueError):
        FrameworkConfig(framework="badfw")
