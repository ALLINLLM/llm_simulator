# tests/test_deepseek_v4.py
import pytest

from helpers import make_profile, spec_stats
from llmsim.model.statistics import compute_flops_graph
from llmsim.model.execution import infer_shapes
from llmsim.model.metadata import extract_model_meta
from llmsim.model.operators import create_operator

V32 = {
    "architectures": ["DeepseekV32ForCausalLM"], "model_type": "deepseek_v32",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3, "num_nextn_predict_layers": 1,
    "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64, "v_head_dim": 128,
    "index_topk": 2048, "index_n_heads": 64, "index_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}

V4 = {
    "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
    "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
    "num_experts_per_tok": 6, "num_nextn_predict_layers": 1,
    "q_lora_rank": 1536, "index_topk": 512, "index_n_heads": 64,
    "index_head_dim": 128, "o_groups": 16, "o_lora_rank": 1024,
    "hc_mult": 4, "hc_sinkhorn_iters": 20, "sliding_window": 128,
    "compress_rates": {"compressed_sparse_attention": 4,
                       "heavily_compressed_attention": 128},
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
    "expert_dtype": "fp4",
}


def test_v32_kv_and_indexer():
    m = extract_model_meta(V32)
    prof = make_profile(m)
    assert prof.kv_bytes_per_token(m, "fp8", 1, 1) == pytest.approx((512 + 64 + 128) * 61 * 1.0)
    assert prof.kv_bytes_per_token(m, "fp8", 1, 2) == pytest.approx((512 + 64 + 128) * 61 * 0.5)
    ws = spec_stats(m)
    assert ws.main_params == sum(c.params for c in ws.components if c.name != "mtp")


def test_v32_attention_topk_in_operator():
    op = create_operator("attn_mla", "attention", ["q"], ["c"],
                         attrs={"op_type": "attn_mla", "num_heads": 128,
                                "head_dim": 192, "index_topk": 2048})
    tokens = 8192
    assert op.infer_flops([[1, tokens, 1]], ctx={"kv_len": tokens}) == \
        pytest.approx(4 * 1 * 2048 * 128 * 192)


def _eff(meta, lt, tokens):
    if lt == "sliding_attention":
        return min(tokens, meta.sliding_window or tokens)
    if lt == "compressed_sparse_attention":
        return min(tokens // meta.compress_rates["compressed_sparse_attention"],
                   meta.index_topk or tokens)
    return tokens // meta.compress_rates["heavily_compressed_attention"]


def test_v4_attention_flops_via_graph():
    m = extract_model_meta(V4)
    prof = make_profile(m)
    g = prof.graph
    tokens = 8192
    fl = compute_flops_graph(g, tokens=tokens)
    from collections import Counter
    counts = Counter(m.layer_types)
    attn_sum = 0.0
    for lt, n in counts.items():
        kv_eff = _eff(m, lt, tokens)
        if kv_eff <= 0:
            continue
        attn_sum += n * 4 * 1 * tokens * kv_eff * m.num_attention_heads * m.head_dim
    from llmsim.model.statistics import graph_flops_by_kind
    assert graph_flops_by_kind(g, tokens=tokens)["attention"] \
        == pytest.approx(attn_sum, rel=1e-6)


def test_v4_profile_and_totals():
    m = extract_model_meta(V4)
    assert m.arch_family == "deepseek_v4" and m.expert_dtype == "fp4"
    ws = spec_stats(m)
    assert ws.total_params == pytest.approx(1.6e12, rel=0.05)
    assert ws.active_excl_embed == pytest.approx(49e9, rel=0.03)
    names = {c.name for c in ws.components}
    assert {"attention", "mhc", "compressor_csa", "compressor_hca",
            "routed_experts", "mtp", "embed", "lm_head"} <= names
    routed = next(c for c in ws.components if c.name == "routed_experts")
    assert routed.dtype == "fp4"
    mtp = next(c for c in ws.components if c.name == "mtp")
    assert mtp.scale_bytes > 0


def test_v4_default_layer_schedule_and_infershape():
    m = extract_model_meta(V4)
    assert m.layer_types[0] == "sliding_attention"
    assert m.layer_types[1] == "sliding_attention"
    assert "compressed_sparse_attention" in m.layer_types
    assert "heavily_compressed_attention" in m.layer_types
    assert m.mlp_layer_types[:3] == ["hash_moe"] * 3
    g = make_profile(m, tp_size=2).graph
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    types = {o.op_type for o in g.operators}
    assert {"compressor_csa", "compressor_hca", "indexer_topk", "sparse_attn",
            "hc_expand", "hc_collapse", "hash_moe_router"}.issubset(types)
