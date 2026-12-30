import pytest

from helpers import make_profile, spec_stats
from llmsim.model.execution import infer_shapes
from llmsim.model.metadata import extract_model_meta
from llmsim.model.models import get_profile

GLM5 = {
    "architectures": ["Glm5ForCausalLM"], "model_type": "glm5",
    "num_hidden_layers": 62, "hidden_size": 6144, "num_attention_heads": 48,
    "num_key_value_heads": 8, "vocab_size": 154368, "head_dim": 128,
    "intermediate_size": 10944, "moe_intermediate_size": 2048,
    "n_routed_experts": 160, "n_shared_experts": 1, "num_experts_per_tok": 8,
    "first_k_dense_replace": 1, "num_nextn_predict_layers": 1,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}


def test_glm5_routes_to_glm_profile():
    prof = get_profile(GLM5)
    assert prof.family == "glm5"
    from llmsim.model.models.generic import GLMProfile
    assert prof is GLMProfile


def test_glm5_meta_and_arch_family():
    m = extract_model_meta(GLM5)
    assert m.arch_family == "glm5" and m.is_moe
    assert m.num_experts == 160 and m.num_experts_per_tok == 8
    assert m.head_dim == 128 and m.dtype == "fp8"


def test_glm5_kv_cache_gqa_formula():
    m = extract_model_meta(GLM5)
    prof = make_profile(m)
    assert prof.kv_bytes_per_token(m, "bf16", tp=1, pp=1) \
        == pytest.approx(2.0 * 62 * 8 * 128 * 2.0)
    assert prof.kv_bytes_per_token(m, "bf16", tp=2, pp=1) \
        == pytest.approx(2.0 * 62 * 4 * 128 * 2.0)


def test_glm5_mtp_component_formula():
    m = extract_model_meta(GLM5)
    ws = spec_stats(m)
    by = {c.name: c for c in ws.components}
    mtp = by["mtp"]
    h, nh, nkv, hd, ih = (m.hidden_size, m.num_attention_heads,
                          m.num_key_value_heads, m.head_dim, m.intermediate_size)
    each = (nh + 2 * nkv) * hd * h + nh * hd * h + 3 * h * ih + 2 * h
    assert mtp.params == each * m.num_nextn_predict_layers
    assert mtp.active_params == 0
    assert ws.main_params == sum(c.params for c in ws.components if c.name != "mtp")
    assert ws.total_params > ws.main_params


def test_glm5_graph_infers_clean():
    m = extract_model_meta(GLM5)
    g = make_profile(m, tp_size=2).graph
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    types = {o.op_type for o in g.operators}
    assert {"qkv_proj", "moe_gateup", "moe_down"} <= types
    assert any("moe_router" in o.name for o in g.operators)


def test_glm5_fp8_quant_pairs_and_fp8_weights():
    """R20/R22 对齐：GLM fp8 模型权重解析为 fp8，线性层插 quant 对。"""
    m = extract_model_meta(GLM5)
    from helpers import build_graph
    g = build_graph(m, tp_size=2)
    qmms = [o for o in g.operators if o.kernel == "quant_matmul"]
    assert qmms, "fp8 GLM graph must contain quant_matmul ops"
    names = [o.name for o in g.operators]
    for o in qmms:
        i = names.index(o.name)
        assert names[i - 1].endswith("_quant"), o.name
    assert g.tensors["embed.weight"].dtype == "bf16"     # fixed 组件
    ws = spec_stats(m)
    layers = next(c for c in ws.components if c.name == "layers")
    assert layers.dtype == "fp8"


def test_glm5_dense_prefix_respected():
    cfg = dict(GLM5, num_hidden_layers=4, first_k_dense_replace=2)
    m = extract_model_meta(cfg)
    g = make_profile(m, tp_size=1).graph
    dls = [(d.layer_type, d.num_layers) for d in g.spec.decode_layers]
    assert ("dense", 2) in dls and ("moe", 2) in dls and ("mtp", 1) in dls


def test_glm5_offline_example_analyze(tmp_path, capsys):
    from pathlib import Path
    from llmsim.cli.main import main
    cfg = Path("examples/analyze_glm5.yaml")
    out = tmp_path / "glm5"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "total params" in txt and "mtp" in txt
    assert not (out / "report.json").exists()
    assert (out / "prefill/model.json").exists() and (out / "decode/model.json").exists()
