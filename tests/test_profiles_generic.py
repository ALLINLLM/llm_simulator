from helpers import make_profile, spec_stats
from llmsim.model.metadata import extract_model_meta
from llmsim.model.models import get_profile
from llmsim.model.operators import create_operator

LLAMA = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32,
    "num_key_value_heads": 8, "intermediate_size": 11008,
    "vocab_size": 32000, "max_position_embeddings": 4096, "head_dim": 128,
}


def test_generic_profile_selected():
    assert get_profile(LLAMA).family == "generic"


def test_generic_spec_stats_are_authoritative():
    meta = extract_model_meta(LLAMA)
    prof = make_profile(meta)
    ws = prof.spec.weight_stats
    names = {c.name for c in ws.components}
    # norm 权重按 kind 折入 "layers"（R18 约定），无独立 norm_final 组件
    assert {"embed", "layers", "lm_head"} <= names
    assert ws.total_params > 0


def test_generic_kv_cache_formula():
    meta = extract_model_meta(LLAMA)
    prof = make_profile(meta)
    assert prof.kv_bytes_per_token(meta, "bf16", tp=2, pp=1) == 2.0 * 32 * 4 * 128 * 2.0


def test_unknown_deepseek_variant_falls_back():
    assert get_profile(dict(LLAMA, model_type="deepseek_v9")).family == "generic"


def test_attention_flops_infer_in_class():
    # L*4*n_req*s^2*nh*dh：L 由 attrs num_layers 折叠，tp 由 compute_flops_graph 除
    op = create_operator("attn", "attention", ["q"], ["c"],
                         attrs={"op_type": "attn", "num_heads": 32, "head_dim": 128,
                                "num_layers": 32})
    s, n_req = 64, 2
    assert op.infer_flops([[1, s, 1]], ctx={"tokens": s}) == 4 * s * s * 32 * 128
    assert op.infer_flops([[1, s, 1]], ctx={"kv_len": 8}) == 4 * 1 * 8 * 32 * 128
