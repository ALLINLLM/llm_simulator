from llmsim.sim.compute import compute_estimate
from llmsim.sim.config import (FrameworkConfig, InferConfig, SpecDecodeConfig, PrefixCachingConfig)
from llmsim.backends import get_gpu, CpuOverheadSpec
from llmsim.model.metadata import ModelMeta, estimate_active_params, estimate_num_params

def meta():
    m = ModelMeta(architecture="QForCausalLM", model_type="q",
                  num_hidden_layers=2, hidden_size=128, num_attention_heads=8,
                  num_key_value_heads=4, head_dim=16, intermediate_size=512,
                  vocab_size=1000, max_position_embeddings=1024)
    m.n_params = 250_000
    return m

def test_basic_result_positive():
    r = compute_estimate(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(),
                         InferConfig(input_tokens=64, output_tokens=32))
    assert r.ttft_s > 0 and r.tpot_ms > 0 and r.throughput_tps > 0
    assert r.prefill_flops > 0

def test_faster_gpu_faster():
    r1 = compute_estimate(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    r2 = compute_estimate(meta(), FrameworkConfig(), get_gpu("b200"), CpuOverheadSpec(), InferConfig(32, 16))
    assert r2.prefill_time_s < r1.prefill_time_s

def test_cpu_overhead_adds():
    r1 = compute_estimate(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(us_per_token_cpu=0.01), InferConfig(32, 16))
    r2 = compute_estimate(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(us_per_token_cpu=100.0), InferConfig(32, 16))
    assert r2.tpot_ms > r1.tpot_ms or r2.throughput_tps <= r1.throughput_tps

def test_spec_decode_speedup():
    base = FrameworkConfig()
    sp = FrameworkConfig(spec_decode=SpecDecodeConfig(enabled=True, num_spec_tokens=4, draft_hit_rate=0.9))
    r1 = compute_estimate(meta(), base, get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 64))
    r2 = compute_estimate(meta(), sp, get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 64))
    assert r2.tpot_ms < r1.tpot_ms

def test_prefix_caching_reduces_prefill():
    base = FrameworkConfig()
    pc = FrameworkConfig(prefix_caching=PrefixCachingConfig(enabled=True, prefix_hit_ratio=0.5))
    r1 = compute_estimate(meta(), base, get_gpu("h200"), CpuOverheadSpec(), InferConfig(64, 16))
    r2 = compute_estimate(meta(), pc, get_gpu("h200"), CpuOverheadSpec(), InferConfig(64, 16))
    assert r2.prefill_time_s < r1.prefill_time_s

def test_tp_reduces_time():
    r1 = compute_estimate(meta(), FrameworkConfig(tp_size=1), get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    r2 = compute_estimate(meta(), FrameworkConfig(tp_size=2), get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    assert r2.prefill_time_s <= r1.prefill_time_s

def test_tp_scales_prefill():
    r1 = compute_estimate(meta(), FrameworkConfig(tp_size=1), get_gpu("h200"), CpuOverheadSpec(), InferConfig(64, 32))
    r2 = compute_estimate(meta(), FrameworkConfig(tp_size=2), get_gpu("h200"), CpuOverheadSpec(), InferConfig(64, 32))
    assert r2.prefill_flops < r1.prefill_flops
    assert r2.prefill_time_s < r1.prefill_time_s
    assert r2.ttft_s < r1.ttft_s

def test_moe_decode_flops_use_active_params():
    m = meta()
    m.num_experts = 4
    m.num_experts_per_tok = 2
    m.moe_intermediate_size = 128
    m.n_params = estimate_num_params(m)
    r = compute_estimate(m, FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    active = estimate_active_params(m)
    assert active < m.n_params
    assert r.decode_flops_per_token > 2 * active
    assert r.decode_flops_per_token < 2 * m.n_params
