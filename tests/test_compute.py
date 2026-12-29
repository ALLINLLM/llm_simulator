# tests/test_compute.py
import pytest

from helpers import make_profile
from llmsim.backends import get_gpu, HardwareConfig
from llmsim.config.config import (FrameworkConfig, SimConfig, InferConfig,
                                  SamplingConfig, SpecDecodeConfig, PrefixCachingConfig)
from llmsim.model.metadata import extract_model_meta, ModelMeta
from llmsim.sim.compute import compute_estimate


def profile(**over):
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
           "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
           "num_key_value_heads": 4, "head_dim": 16, "intermediate_size": 512,
           "vocab_size": 1000, "max_position_embeddings": 1024}
    cfg.update(over)
    return make_profile(extract_model_meta(cfg))


def est(prof, fw=None, infer=None, **kw):
    """按 SIMWorker 的装配口径估算：profile 以当前 FrameworkConfig 重建。

    graph 驱动路径的 TP/EP 缩放由建图时的权重/形状切分承担，因此并行缩放测试必须先按 fw 建图再估算。
    """
    fw = fw or FrameworkConfig()
    cls = prof.meta.model_profile_cls
    if cls is None:
        from llmsim.model.models import get_profile
        cls = get_profile({"model_type": prof.meta.model_type,
                           "architectures": [prof.meta.architecture]})
    built = cls(prof.meta, fw)
    sc = SimConfig(framework=fw, infer=infer or InferConfig(32, 16), **kw)
    return compute_estimate(built, sc, get_gpu(sc.hardware.backend))


def test_basic_result_positive():
    r = est(profile(), infer=InferConfig(64, 32))
    assert r.ttft_s > 0 and r.tpot_ms > 0 and r.throughput_tps > 0 and r.prefill_flops > 0


def test_faster_gpu_faster():
    fw = FrameworkConfig()
    p = profile()
    r1 = est(p, fw, hardware=HardwareConfig(backend='h200'))
    r2 = est(p, fw, hardware=HardwareConfig(backend='b200'))
    assert r2.prefill_time_s < r1.prefill_time_s


def test_cpu_overhead_adds():
    p = profile()
    fast, slow = [HardwareConfig.from_dict({'cpu': {'us_per_token_cpu': cost}}) for cost in (0.01, 100)]
    r1, r2 = est(p, hardware=fast), est(p, hardware=slow)
    assert r2.tpot_ms > r1.tpot_ms and r2.throughput_tps < r1.throughput_tps


def test_spec_decode_speedup():
    p = profile()
    base = est(p)
    sp = FrameworkConfig(spec_decode=SpecDecodeConfig(enabled=True, num_spec_tokens=4,
                                                      draft_hit_rate=0.9))
    assert est(p, sp, InferConfig(32, 64)).tpot_ms < base.tpot_ms


def test_prefix_caching_reduces_prefill():
    p = profile()
    pc = FrameworkConfig(prefix_caching=PrefixCachingConfig(enabled=True,
                                                            prefix_hit_ratio=0.5))
    assert est(p, pc, InferConfig(64, 16)).prefill_time_s < est(p, infer=InferConfig(64, 16)).prefill_time_s


def test_tp_scales_compute_but_link_can_dominate():
    """graph 路径的 TP 缩放：权重/形状在建图时按 tp_size 切分，单卡 FLOPs 减半。"""
    p = profile()
    r1 = est(p, FrameworkConfig(tp_size=1), InferConfig(64, 32))
    r2 = est(p, FrameworkConfig(tp_size=2), InferConfig(64, 32))
    assert r2.prefill_flops == pytest.approx(r1.prefill_flops / 2, rel=0.05)
    assert r2.comm_time_s > r1.comm_time_s == 0
    fast = est(p, FrameworkConfig(tp_size=2), InferConfig(64, 32),
               hardware=HardwareConfig(interconnect_bw_gbps=10000))
    assert fast.prefill_flops == r2.prefill_flops
    assert fast.ttft_s < r1.ttft_s < r2.ttft_s


def test_reasoning_tokens_add_to_prefill():
    p = profile()
    fw = FrameworkConfig(sampling=SamplingConfig(reasoning_tokens=64, system_tokens=8))
    rs = est(p, fw, InferConfig(32, 16))
    assert rs.prefill_time_s > est(p, infer=InferConfig(32, 16)).prefill_time_s
    assert rs.reasoning_tokens == 64 and rs.answer_tokens == 16


def test_moe_decode_flops_bounded_by_active():
    p = profile(num_local_experts=4, num_experts_per_tok=2, moe_intermediate_size=128)
    r = est(p)
    dense = est(profile())
    assert r.decode_flops_per_token < dense.decode_flops_per_token


def test_sp_dp_cp_ep_parallelism():
    """SP(=TP，建图时切分)、DP(吞吐线性扩展)、PCP/DCP(compute_estimate 按 cp 收缩)。"""
    p = profile()
    assert FrameworkConfig(tp_size=2).parallel.sp_size == 1
    assert FrameworkConfig(tp_size=2, enable_sp=True).parallel.sp_size == 2
    r1 = est(p, FrameworkConfig(tp_size=1), InferConfig(64, 32))
    r2 = est(p, FrameworkConfig(tp_size=2), InferConfig(64, 32))
    assert r2.prefill_flops < r1.prefill_flops and r2.comm_time_s > 0
    r1 = est(p, FrameworkConfig(tp_size=1, dp_size=1), InferConfig(32, 16))
    r4 = est(p, FrameworkConfig(tp_size=1, dp_size=4), InferConfig(32, 16))
    assert r4.throughput_tps > r1.throughput_tps
    mqa = profile(num_key_value_heads=1)
    tp = est(mqa, FrameworkConfig(tp_size=4), InferConfig(64, 32))
    dcp = est(mqa, FrameworkConfig(tp_size=4, dcp_size=4), InferConfig(64, 32))
    assert dcp.prefill_flops == tp.prefill_flops
    assert dcp.prefill_time_s == tp.prefill_time_s
    assert dcp.decode_flops_per_token == tp.decode_flops_per_token  # 收集 Q，KV 读量下降而非 GEMM /4
    assert dcp.comm_time_s > 0


def test_ep_splits_expert_flops():
    """MoE 专家切分：专家权重按 tp×cp/ep 的 world 在建图时切分，
    ep_size=8（每专家单卡）与纯 TP=8 的单卡专家 FLOPs 等价，
    均为 serial 的 1/8 量级；EP 额外引入 dispatch/combine 通信算子。"""
    p = profile(num_hidden_layers=2, hidden_size=64, num_attention_heads=8,
                num_key_value_heads=8, intermediate_size=128, moe_intermediate_size=32,
                n_routed_experts=16, n_shared_experts=1, num_experts_per_tok=2,
                first_k_dense_replace=0, kv_lora_rank=8, q_lora_rank=16,
                qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8,
                architectures=["DeepseekV3ForCausalLM"], model_type="deepseek_v3")
    serial = est(p, FrameworkConfig(tp_size=1), InferConfig(64, 32))
    tp = est(p, FrameworkConfig(tp_size=8), InferConfig(64, 32))
    ep = est(p, FrameworkConfig(tp_size=8, ep_size=8), InferConfig(64, 32))
    assert ep.prefill_flops < serial.prefill_flops
    # 纯 TP 与 EP 对专家权重的切分粒度一致（world=8），单卡专家 FLOPs 相同
    assert tp.prefill_flops == pytest.approx(ep.prefill_flops, rel=0.05)


def test_pcp_only_shards_token_work():
    p = profile(architectures=['DeepseekV3ForCausalLM'], model_type='deepseek_v3',
                kv_lora_rank=8, q_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8)
    hw = HardwareConfig(interconnect_bw_gbps=100)
    r1 = est(p, FrameworkConfig(), InferConfig(64, 32), hardware=hw)
    pcp = est(p, FrameworkConfig(pcp_size=4), InferConfig(64, 32), hardware=hw)
    # PCP 分片只作用于逐 token 计算。恢复采样位置后每个请求仍做一次完整 lm_head 和 softmax。
    lm = (2 * p.meta.hidden_size + 5) * p.meta.vocab_size * FrameworkConfig().batch.num_requests
    assert pcp.prefill_flops == (r1.prefill_flops - lm) // 4 + lm
    assert pcp.comm_time_s > r1.comm_time_s
    assert pcp.decode_step_time_s == pytest.approx(r1.decode_step_time_s)


def test_graph_flops_matches_hand_formula():
    from llmsim.model.statistics import compute_flops_graph
    prof = make_profile(extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 16, "intermediate_size": 512,
        "vocab_size": 1000, "max_position_embeddings": 512,
    }))
    g = prof.graph
    fl = compute_flops_graph(g, tokens=64)
    s, h = 64, 128
    qkv = 2 * s * h * ((8 + 2 * 8) * 16)
    o = 2 * s * h * (8 * 16)
    gu = 2 * s * h * (2 * 512)
    dd = 2 * s * 512 * h
    lm = 2 * 1 * h * 1000      # index_array last-token gather：仅 1 个采样位置
    attn = 2 * (4 * s * s * 8 * 16)
    expect = 2 * (qkv + o + gu + dd) + lm + attn
    assert fl == pytest.approx(expect, rel=0.02)


def test_compute_decode_uses_graph_flops_avg_kv():
    from llmsim.model.statistics import compute_flops_graph
    p = profile()
    r = est(p, infer=InferConfig(8, 4))
    assert r.decode_flops_per_token == compute_flops_graph(p.graph, kv_len=8 + 4 // 2)
    assert r.decode_flops_per_token > compute_flops_graph(p.graph, kv_len=8)
