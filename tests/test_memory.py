# tests/test_memory.py
import pytest

from helpers import make_profile
from llmsim.backends import GPUSpec, get_gpu
from llmsim.config.config import (BatchConfig, ChunkedPrefillConfig, FrameworkConfig,
                                  SamplingConfig, framework_from_dict)
from llmsim.model.metadata import extract_model_meta, ModelMeta
from llmsim.config import load_calibration
from llmsim.sim.memory import compute_memory

GPU = GPUSpec(name="h200", tflops_bf16=989.0, tflops_fp16=989.0,
              mem_bw_gbps=3350.0, vram_per_card_gb=141.0)

V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3, "num_nextn_predict_layers": 1,
    "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64, "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}


def profile(**over):
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
           "num_hidden_layers": 4, "hidden_size": 256, "num_attention_heads": 8,
           "num_key_value_heads": 4, "head_dim": 32, "intermediate_size": 1024,
           "vocab_size": 2000, "max_position_embeddings": 512}
    cfg.update(over)
    return make_profile(extract_model_meta(cfg))


def mem(prof, fw=None):
    return compute_memory(prof, prof.meta, fw or FrameworkConfig(), GPU)


def test_weights_scale():
    m = mem(profile())
    assert m.weights_gb > 0 and m.kv_cache_gb > 0


def test_tp_pp_split_weights_kv():
    # 图驱动路径的 TP 切分在建图时生效（spec 权重已是每卡口径），因此 tp=4
    # 必须用 tp=4 建图（与引擎按 fw 并行度建图的契约一致），不能复用 tp=1 的
    # profile；PP 摊分在 memory 侧生效，可复用同一 profile。
    m1 = mem(profile(), FrameworkConfig(tp_size=1))
    m4 = mem(make_profile(profile().meta, tp_size=4), FrameworkConfig(tp_size=4))
    assert m4.weights_gb < m1.weights_gb and m4.kv_cache_gb < m1.kv_cache_gb
    p = profile()
    a, b = mem(p, FrameworkConfig(pp_size=1)), mem(p, FrameworkConfig(pp_size=2))
    assert b.weights_gb < a.weights_gb and b.kv_cache_gb < a.kv_cache_gb


def test_chunked_reduces_activation():
    p = profile()
    a = mem(p, FrameworkConfig(chunked_prefill=ChunkedPrefillConfig(enabled=False)))
    b = mem(p, FrameworkConfig(chunked_prefill=ChunkedPrefillConfig(
        enabled=True, chunk_size_tokens=256)))
    assert b.activation_gb < a.activation_gb


def test_cards_needed():
    p = profile()
    fw = FrameworkConfig(batch=BatchConfig(max_num_seqs=4, num_requests=4),
                         chunked_prefill=ChunkedPrefillConfig(enabled=True,
                                                              chunk_size_tokens=128))
    m = mem(p, fw)
    assert m.fits_single is True and m.cards_needed == 1


def test_calibration_loads():
    c = load_calibration()
    assert c["fragmentation"]["kv_frag_ratio"] == 0.05


def test_dp_replicates_and_sp_folds_into_tp():
    """DP 是整模型副本不摊薄权重，也不计入 total_cards（=world×pp，DP 副本另计）。"""
    p = profile()
    a = mem(p, FrameworkConfig(tp_size=1, dp_size=1))
    b = mem(p, FrameworkConfig(tp_size=1, dp_size=4))
    assert b.weights_gb == pytest.approx(a.weights_gb, rel=1e-9)
    assert b.per_card_detail["total_cards"] == 1
    assert b.per_card_detail["dp_size"] == 4
    assert b.cards_needed == 4
    a = mem(p, FrameworkConfig(tp_size=1))
    with pytest.raises(ValueError, match="重新构建"):
        mem(p, FrameworkConfig(tp_size=4))
    p = make_profile(p.meta, tp_size=4)
    b = mem(p, FrameworkConfig(tp_size=4))
    assert b.activation_gb == pytest.approx(a.activation_gb)
    assert b.kv_cache_gb < a.kv_cache_gb
    sp = mem(p, FrameworkConfig(tp_size=4, enable_sp=True))
    assert sp.activation_gb == pytest.approx(b.activation_gb * (0.5 + 0.5 / 4))
    assert sp.kv_cache_gb == b.kv_cache_gb


def test_dcp_splits_kv_pcp_not():
    p = make_profile(extract_model_meta(V3), tp_size=4)
    base = mem(p, FrameworkConfig(tp_size=4))
    dcp = mem(p, FrameworkConfig(tp_size=4, dcp_size=4))
    pcp = mem(p, FrameworkConfig(tp_size=4, pcp_size=4))
    assert dcp.kv_cache_gb == pytest.approx(base.kv_cache_gb / 4)
    assert dcp.activation_gb == base.activation_gb
    assert pcp.kv_cache_gb == base.kv_cache_gb
    assert pcp.activation_gb == pytest.approx(base.activation_gb / 4)
    assert pcp.per_card_detail['world_size'] == 16
    assert dcp.per_card_detail['world_size'] == 4


def test_gqa_replicated_kv_never_zero():
    p = make_profile(profile(num_key_value_heads=2).meta, tp_size=4)
    base = mem(p, FrameworkConfig(tp_size=4))
    assert base.per_card_detail['kv_bytes_per_token'] == 2 * 4 * 32 * 2
    serial = make_profile(p.meta).weight_stats
    assert p.weight_stats.total_params == serial.total_params
    assert p.weight_stats.active_excl_embed == serial.active_excl_embed
    assert sum(c.card_params for c in p.weight_stats.components) > serial.total_params / 4
    assert mem(p, FrameworkConfig(tp_size=4, dcp_size=2)).kv_cache_gb == base.kv_cache_gb / 2
    with pytest.raises(ValueError, match='KV'):
        mem(p, FrameworkConfig(tp_size=4, dcp_size=4))


def test_memory_uses_checkpoint_fp8_by_default():
    prof = make_profile(extract_model_meta(V3))
    fw = framework_from_dict({})
    fw.quant = prof.meta.quant.method
    m = mem(prof, fw)
    ws = prof.spec.weight_stats
    assert m.weights_gb == pytest.approx(
        ws.bytes_with_quant("fp8") / fw.tp_size / fw.pp_size / 1e9, rel=1e-6)
    assert m.per_card_detail["dtype_bytes"] == 1.0
    # fp8 权重（mla/dense_ffn/routed_experts/mtp）须显著低于 bf16 等效
    assert ws.total_bytes < ws.total_params * 2.0 * 0.99


def test_memory_kv_cache_deepseek_latent():
    prof = make_profile(extract_model_meta(V3))
    fw = framework_from_dict({"quant": "fp8"})
    m = mem(prof, fw)
    expect = (512 + 64) * 61 * 1.0 * fw.batch.max_num_seqs \
        * prof.meta.max_position_embeddings / 1e9
    assert m.kv_cache_gb == pytest.approx(expect)
    assert m.per_card_detail["kv_bytes_per_token"] == pytest.approx((512 + 64) * 61 * 1.0)


def test_tp_ep_parallel_weights():
    """tp8/ep8 下图驱动 profile 的权重已是每卡口径（建图时切分），
    memory 侧只补 PP 摊分、不再 ÷tp（否则双重除）。"""
    from llmsim.model.models import get_profile
    meta = extract_model_meta(V3)
    fw8 = framework_from_dict({"quant": "fp8", "parallel": {"tp_size": 8, "ep_size": 8}})
    prof8 = get_profile({"model_type": meta.model_type,
                         "architectures": [meta.architecture]})(meta, fw8, False)
    m_ep = mem(prof8, fw8)
    m_serial = mem(make_profile(meta), framework_from_dict({"quant": "fp8"}))
    ws = prof8.spec.weight_stats
    assert "routed_experts" in {c.name for c in ws.components}
    assert ws.bytes_with_quant("fp8") / 1e9 == pytest.approx(m_serial.weights_gb)
    assert sum(c.card_params for c in ws.components) == 98_625_442_816
    assert m_ep.weights_gb == pytest.approx(98.98754614)
    assert ws.bytes_with_quant("fp8", local=True) / 1e9 == pytest.approx(m_ep.weights_gb)
    assert m_ep.weights_gb < m_serial.weights_gb
    fw_dp = FrameworkConfig(tp_size=8, ep_size=8, dp_size=4, quant='fp8')
    assert mem(prof8, fw_dp).cards_needed == 32
    with pytest.raises(ValueError, match='改变 EP'):
        mem(prof8, FrameworkConfig(tp_size=8))


def test_beam_width_multiplies_kv_and_traffic_exposed():
    p = profile()
    a = mem(p, FrameworkConfig(sampling=SamplingConfig(beam_width=1)))
    b = mem(p, FrameworkConfig(sampling=SamplingConfig(beam_width=4)))
    assert b.kv_cache_gb == pytest.approx(a.kv_cache_gb * 4, rel=1e-9)
    prof = make_profile(extract_model_meta(V3))
    assert mem(prof, framework_from_dict({"quant": "fp8"})).traffic_gb >= 0
