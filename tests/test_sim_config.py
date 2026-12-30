import pytest
from llmsim.model.structure import ParallelConfig
from llmsim.backends import HardwareConfig
from llmsim.config import (
    FrameworkConfig, SamplingConfig, SimConfig, framework_from_dict, sim_config_from_dict,
)

def test_framework_basic():
    fw = FrameworkConfig()
    assert fw.framework == "vllm"
    assert fw.chunked_prefill.enabled is True

def test_framework_from_dict():
    d = {"name": "sglang", "parallel": {"tp_size": 2, "pp_size": 1},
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
    d = {"hardware": {"backend": "b300", "cpu": {"num_sched_cores": 16}},
         "framework": {"name": "vllm"},
         "infer": {"input_tokens": 128, "output_tokens": 64}}
    sc = sim_config_from_dict(d)
    assert sc.hardware.backend == "b300"
    assert sc.hardware.cpu.num_sched_cores == 16
    assert sc.infer.output_tokens == 64

def test_invalid_framework_raises():
    with pytest.raises(ValueError):
        FrameworkConfig(framework="badfw")


def test_parallel_config_world_size():
    """vLLM world = tp×pcp；DCP 和 SP 不额外占卡。"""
    p = ParallelConfig(tp_size=2, pp_size=2, dp_size=2, pcp_size=2, dcp_size=2, enable_sp=True)
    assert p.world_size == 4            # tp*cp (sp folded into tp)
    assert p.total_cards == 8           # world*pp (dp 不计入)
    assert p.sp_size == p.tp_size == 2  # SP == TP (vLLM)
    assert ParallelConfig().world_size == 1

@pytest.mark.parametrize('framework,pcp,dcp,group,hp', [
    ('vllm', 1, 1, 1, 8),
    ('vllm', 1, 4, 4, 2),
    ('vllm', 1, 8, 8, 1),
    ('vllm', 4, 1, 1, 8),
    ('vllm', 4, 4, 1, 8),
    ('vllm', 4, 32, 8, 1),
    ('sglang', 1, 4, 4, 2),
    ('sglang', 4, 1, 1, 2),
])
def test_decode_head_parallel_layout(framework, pcp, dcp, group, hp):
    par = ParallelConfig(framework=framework, tp_size=8, pcp_size=pcp, dcp_size=dcp)
    assert par.dcp_tp_group_size == group
    assert par.decode_head_parallel_size == hp
    assert group * hp == par.attention_tp_size


def test_parallel_config_validation():
    with pytest.raises(ValueError):
        ParallelConfig(tp_size=0)
    with pytest.raises(ValueError):
        ParallelConfig(tp_size=2, pcp_size=2, ep_size=2)   # ep != world(4)
    with pytest.raises(ValueError, match='divisible'):
        ParallelConfig(tp_size=2, dcp_size=4)
    with pytest.raises(ValueError, match='dcp_size'):
        ParallelConfig(tp_size=4, pcp_size=4, dcp_size=2)


@pytest.mark.parametrize('key', ['cp_mode', 'cp_size', 'sp_size'])
def test_removed_parallel_aliases(key):
    with pytest.raises(ValueError, match=key):
        framework_from_dict({'parallel': {key: 2}})


def test_flat_parallel_fields_cannot_override_parallel_block():
    with pytest.raises(ValueError, match='tp_size'):
        framework_from_dict({'tp_size': 2, 'parallel': {'tp_size': 4}})


def test_framework_parallel_property():
    fw = FrameworkConfig(tp_size=4, dp_size=2, dcp_size=2)
    assert fw.parallel.world_size == 4
    assert (fw.parallel.pcp_size, fw.parallel.dcp_size) == (1, 2)
    assert fw.parallel.sp_size == 1
    assert framework_from_dict({'parallel': {'tp_size': 4, 'enable_sp': True}}).parallel.sp_size == 4
    sgl = FrameworkConfig(framework='sglang', tp_size=8, pcp_size=4).parallel
    assert sgl.world_size == 8 and sgl.attention_tp_size == 2

def test_phase_parallel_overrides_inherit_shared_fields():
    fw = framework_from_dict({
        'parallel': {
            'tp_size': 4,
            'dp_size': 2,
            'prefill': {'tp_size': 8, 'pcp_size': 2},
            'decode': {'tp_size': 2, 'dcp_size': 2},
        },
    })
    pre = fw.parallel_for(prefill=True)
    dec = fw.parallel_for(prefill=False)
    assert (pre.tp_size, pre.pcp_size, pre.dp_size) == (8, 2, 2)
    assert (dec.tp_size, dec.dcp_size, dec.dp_size) == (2, 2, 2)
    assert pre.pp_size == dec.pp_size == 1
    assert fw.parallel == pre


def test_ep_covers_world():
    p = ParallelConfig(tp_size=4, pp_size=1, ep_size=4)
    assert p.ep_enabled is True
    assert p.ep_size == p.world_size

def test_framework_from_dict_parallel_sampling():
    d = {
        "name": "vllm",
        "parallel": {"tp_size": 4, "dp_size": 2, "pcp_size": 4, "ep_size": 16},
        "sampling": {"temperature": 0.6, "reasoning_tokens": 1024, "beam_width": 4},
    }
    fw = framework_from_dict(d)
    assert fw.tp_size == 4
    assert fw.parallel.dp_size == 2
    assert fw.parallel.pcp_size == 4 and fw.parallel.dcp_size == 1
    assert fw.parallel.ep_size == 16     # 4 TP × 4 PCP
    assert fw.sampling.temperature == 0.6
    assert fw.sampling.reasoning_tokens == 1024
    assert fw.sampling.beam_width == 4

def test_sim_config_hardware():
    sc = sim_config_from_dict({"hardware": {"backend": "h200", "interconnect_bw_gbps": 300, "topology": "ib"}})
    assert sc.hardware.interconnect_bw_gbps == 300
    assert sc.hardware.topology == "ib"
    assert HardwareConfig().topology == "single"

def test_sampling_defaults():
    s = SamplingConfig()
    assert s.beam_width == 1 and s.reasoning_tokens == 0
    assert s.max_new_tokens == 256


def test_expert_pool_scope_does_not_add_ranks():
    local = ParallelConfig(tp_size=2, dp_size=4, ep_size=2)
    shared = framework_from_dict({'parallel': {'tp_size': 2, 'dp_size': 4, 'ep_size': 8}}).parallel
    assert local.ep_dp_size == 1 and shared.ep_dp_size == 4
    assert shared.total_cards == local.total_cards == 2
    with pytest.raises(ValueError, match='ep_size'):
        ParallelConfig(tp_size=2, dp_size=4, ep_size=4)


@pytest.mark.parametrize('key', ['backend', 'cpu', 'gpu_yaml'])
def test_misplaced_hardware_is_not_silently_ignored(key):
    with pytest.raises(ValueError, match=key):
        sim_config_from_dict({key: 'bad'})


def test_independent_calibration_and_precedence(tmp_path):
    from llmsim.backends import get_gpu
    from llmsim.sim.calibration import utilization
    device = tmp_path / 'device.yaml'
    device.write_text('compute_utilization: 0.42\nper_backend: {NVIDIA H200: 0.7}\nlink_latency_us: 5\n')
    policy = tmp_path / 'policy.yaml'
    policy.write_text('framework_utilization: {vllm: 0.5}\npp: {util_penalty: 0.8}\n')
    sc = sim_config_from_dict({'hardware': {'calib_yaml': str(device)}, 'calib_yaml': str(policy)})
    assert sc.hardware.calibration.link_latency_us == 5
    assert sc.hardware.calibration.hbm_utilization == 0.8
    assert utilization(sc, get_gpu('h200')) == 0.7
    assert utilization(sc, get_gpu('b200')) == 0.5
    sc.framework.framework = 'sglang'
    sc.framework.pp_size = 2
    assert utilization(sc, get_gpu('b200')) == pytest.approx(0.42 * 0.8)
    assert SimConfig().hardware.calibration.link_latency_us == 2
    policy.write_text('profile: {link_latency_us: 100}\n')
    with pytest.raises(ValueError, match='profile'):
        sim_config_from_dict({'calib_yaml': str(policy)})


def test_partial_policy_does_not_erase_sibling_settings(tmp_path):
    path = tmp_path / 'policy.yaml'
    path.write_text('fragmentation: {kv_frag_ratio: 0.2}\n')
    sc = sim_config_from_dict({'calib_yaml': str(path)})
    assert sc.calibration['fragmentation'] == {'kv_frag_ratio': 0.2, 'act_overhead_ratio': 0.15,
                                              'sp_activation_fraction': 0.5}
    assert SimConfig().calibration['fragmentation']['kv_frag_ratio'] == 0.05
