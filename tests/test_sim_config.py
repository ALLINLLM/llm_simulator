import pytest
from llmsim.config.config import (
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

from llmsim.config.config import ParallelConfig, HardwareConfig, SamplingConfig

def test_parallel_config_world_size():
    """world = tp×cp（单副本切分卡数）；total_cards = world×pp，DP 是整模型副本不进 total_cards。"""
    p = ParallelConfig(tp_size=2, pp_size=2, dp_size=2, cp_size=2)
    assert p.world_size == 4            # tp*cp (sp folded into tp)
    assert p.total_cards == 8           # world*pp (dp 不计入)
    assert p.sp_size == p.tp_size == 2  # SP == TP (vLLM)
    assert ParallelConfig().world_size == 1

def test_parallel_config_validation():
    with pytest.raises(ValueError):
        ParallelConfig(cp_mode="bogus")
    with pytest.raises(ValueError):
        ParallelConfig(tp_size=0)
    with pytest.raises(ValueError):
        ParallelConfig(tp_size=2, pp_size=1, cp_size=2, ep_size=2)   # ep != world(4)

def test_framework_parallel_property():
    fw = FrameworkConfig(tp_size=2, pp_size=1, dp_size=2, cp_size=4, cp_mode="dcp")
    assert fw.parallel.world_size == 8    # 2*1*4
    assert fw.parallel.cp_mode == "dcp"
    assert fw.parallel.sp_size == 2

def test_ep_covers_world():
    p = ParallelConfig(tp_size=4, pp_size=1, cp_size=1, ep_size=4)
    assert p.ep_enabled is True
    assert p.ep_size == p.world_size

def test_framework_from_dict_parallel_sampling():
    d = {
        "name": "vllm", "tp_size": 4,
        "parallel": {"dp_size": 2, "cp_size": 4, "cp_mode": "dcp", "ep_size": 16},
        "sampling": {"temperature": 0.6, "reasoning_tokens": 1024, "beam_width": 4},
    }
    fw = framework_from_dict(d)
    assert fw.tp_size == 4
    assert fw.parallel.dp_size == 2
    assert fw.parallel.cp_mode == "dcp"
    assert fw.parallel.ep_size == 16     # == world (4*1*4)
    assert fw.sampling.temperature == 0.6
    assert fw.sampling.reasoning_tokens == 1024
    assert fw.sampling.beam_width == 4

def test_sim_config_hardware():
    sc = sim_config_from_dict({"backend": "h200",
                               "hardware": {"interconnect_bw_gbps": 300, "topology": "ib"}})
    assert sc.hardware.interconnect_bw_gbps == 300
    assert sc.hardware.topology == "ib"
    assert HardwareConfig().topology == "single"

def test_sampling_defaults():
    s = SamplingConfig()
    assert s.beam_width == 1 and s.reasoning_tokens == 0
    assert s.max_new_tokens == 256
