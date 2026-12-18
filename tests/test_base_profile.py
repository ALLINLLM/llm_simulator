"""R28：BaseArchProfile——通用模型参数化评估，不做模型结构搭建。

仅凭 config.json 超参解析估算：参数量/激活/权重显存/KV/FLOPs；
spec/graph 恒为 None，analyze 全流程可用（graph dump 跳过）。
"""
import json
from pathlib import Path

import pytest

from llmsim.backends import get_gpu, CpuOverheadSpec
from llmsim.config.config import FrameworkConfig, InferConfig
from llmsim.model.metadata import ModelMeta, extract_model_meta
from llmsim.model.models import get_profile
from llmsim.model.models.base import BaseArchProfile
from llmsim.sim.compute import compute_estimate
from llmsim.sim.memory import compute_memory

LLAMA = {
    "architectures": ["LlamaForCausalLM"], "model_type": "base",
    "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
    "num_key_value_heads": 8, "head_dim": 16, "intermediate_size": 512,
    "vocab_size": 1000, "max_position_embeddings": 512,
}
GLM_MOE = {
    "architectures": ["Glm5ForCausalLM"], "model_type": "base",
    "num_hidden_layers": 4, "hidden_size": 64, "num_attention_heads": 8,
    "num_key_value_heads": 8, "head_dim": 16, "intermediate_size": 256,
    "moe_intermediate_size": 64, "n_routed_experts": 8, "n_shared_experts": 1,
    "num_experts_per_tok": 2, "first_k_dense_replace": 1,
    "num_nextn_predict_layers": 1, "vocab_size": 500,
    "max_position_embeddings": 512,
}


def profile(cfg, fw=None):
    m = cfg if isinstance(cfg, ModelMeta) else extract_model_meta(cfg)
    return BaseArchProfile(m, fw or FrameworkConfig())


def test_routes_to_base_profile_without_structure():
    prof = get_profile(LLAMA)
    assert prof is BaseArchProfile
    m = extract_model_meta(LLAMA)
    assert m.arch_family == "base" and m.model_profile_cls is BaseArchProfile
    p = profile(LLAMA)
    assert p.spec is None and p.graph is None          # R28：不做结构搭建


def test_analytic_weight_stats_dense():
    ws = profile(LLAMA).weight_stats
    h, inter, vocab = 128, 512, 1000
    per_layer = (h * (8 + 2 * 8) * 16 + 8 * 16 * h + 2 * h + 3 * h * inter)
    expect = vocab * h + per_layer * 2 + vocab * h
    assert ws.total_params == expect
    by = {c.name: c for c in ws.components}
    assert {"embed", "layers", "lm_head"} <= set(by)
    assert ws.active_incl_embed == expect
    assert ws.active_excl_embed == expect - vocab * h   # 减 embed（lm_head 保留）


def test_analytic_weight_stats_moe_with_mtp():
    ws = profile(GLM_MOE).weight_stats
    by = {c.name: c for c in ws.components}
    assert "routed_experts" in by and "mtp" in by
    h, mi, E, S, topk, L = 64, 64, 8, 1, 2, 4
    assert by["routed_experts"].params == (E + S) * 3 * h * mi * (L - 1)
    assert by["routed_experts"].active_params == (topk + S) * 3 * h * mi * (L - 1)
    per_layer_attn = h * (8 + 2 * 8) * 16 + 8 * 16 * h + 2 * h
    assert by["mtp"].params == (per_layer_attn + 3 * h * 256 + 2 * h) * 1
    assert by["mtp"].active_params == 0
    assert ws.main_params == sum(c.params for c in ws.components if c.name != "mtp")
    assert ws.active_excl_embed < ws.total_params


def test_kv_cache_gqa_formula():
    p = profile(LLAMA)
    assert p.kv_bytes_per_token(p.meta, "bf16", tp=1, pp=1) \
        == pytest.approx(2.0 * 2 * 8 * 16 * 2.0)
    assert p.kv_bytes_per_token(p.meta, "bf16", tp=2, pp=1) \
        == pytest.approx(2.0 * 2 * 4 * 16 * 2.0)


def test_estimate_flops_prefill_and_decode():
    p = profile(LLAMA)
    ws = p.weight_stats
    dense_active = ws.active_excl_embed
    lm = next(c.params for c in ws.components if c.name == "lm_head")
    s, kv = 64, 128
    matmul = 2.0 * (dense_active + lm) * s
    attn = 2 * 4.0 * s * s * 8 * 16
    assert p.estimate_flops(s, tp=1, ep=1) == pytest.approx(matmul + attn)
    dec = 2.0 * (dense_active + lm) + 2 * 4.0 * 1 * kv * 8 * 16
    assert p.estimate_flops(1, kv_len=kv, tp=1, ep=1) == pytest.approx(dec)


def test_estimate_flops_tp_ep_scaling():
    """dense/lm ÷tp、attention ÷tp；experts ÷ep（ep==1 时随 MoE 层内 TP 切分）。"""
    p = profile(GLM_MOE)
    serial = p.estimate_flops(64, tp=1, ep=1)
    tp8 = p.estimate_flops(64, tp=8, ep=1)
    assert tp8 < serial
    assert tp8 == pytest.approx(serial / 8)   # 全部份额 ÷tp
    ep8 = p.estimate_flops(64, tp=8, ep=8)
    assert ep8 == pytest.approx(tp8)          # experts ÷ep=8 与 ÷tp=8（回退）等价
    ep_only = p.estimate_flops(64, tp=1, ep=8)
    assert ep_only < serial                   # experts ÷ep，dense/attn 不切分
    assert ep_only > tp8                      # dense/attn 仍全量，仅 experts ÷8


def test_compute_memory_and_estimate_work_without_graph():
    m = extract_model_meta(LLAMA)
    p = profile(m, FrameworkConfig(tp_size=2))
    gpu = get_gpu("h200")
    mem = compute_memory(p, m, FrameworkConfig(tp_size=2), gpu)
    assert mem.weights_gb > 0 and mem.kv_cache_gb > 0 and mem.cards_needed >= 1
    comp = compute_estimate(p, m, FrameworkConfig(tp_size=2), gpu,
                            CpuOverheadSpec(), InferConfig(64, 32))
    assert comp.prefill_flops > 0 and comp.decode_flops_per_token > 0
    assert comp.ttft_s > 0 and comp.tpot_ms > 0


def test_worker_engine_end_to_end(tmp_path):
    """analyze 全流程：base 模型跳过 graph dump，报告完整。"""
    from llmsim.cli.main import main
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(LLAMA))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"model: \"{d}\"\nbackend: h200\n"
        "framework: {name: vllm, tp_size: 2, quant: bf16}\n"
        "infer: {input_tokens: 64, output_tokens: 32}\n")
    out = tmp_path / "out"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    assert (out / "report.txt").exists()
    assert "[weights]" in (out / "report.txt").read_text()
    assert not (out / "graph.json").exists()      # R28：无结构图可 dump
    payload = json.loads((out / "report.json").read_text())
    assert payload["model"]["weights"]["total_params"] > 0


def test_infershape_subcommand_reports_unavailable(tmp_path):
    from llmsim.cli.main import main
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(LLAMA))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"model: \"{d}\"\nbackend: h200\n"
        "framework: {name: vllm, tp_size: 1, quant: bf16}\n"
        "infer: {input_tokens: 64, output_tokens: 32}\n")
    assert main(["infershape", "-c", str(cfg), "-o", str(tmp_path / "o")]) == 1


# ---------------------------------------------------------------------------
# R28 验证例子：qwen3.8 / qwen4 / kimi 最新模型（离线 mock 配置）
# ---------------------------------------------------------------------------
def _load_example(name):
    return json.loads(Path(f"examples/models/{name}/config.json").read_text())


@pytest.mark.parametrize("name,total_lo,total_hi", [
    ("qwen3.8", 8e9, 10e9),          # dense ~9B
    ("qwen4", 200e9, 240e9),         # MoE ~220G
    ("kimi-latest", 0.95e12, 1.15e12),  # K2 级 ~1T（GQA 近似，experts 主导）
])
def test_example_models_route_to_base_and_param_range(name, total_lo, total_hi):
    cfg = _load_example(name)
    prof = get_profile(cfg)
    assert prof is BaseArchProfile, name
    ws = profile(cfg).weight_stats
    assert total_lo < ws.total_params < total_hi, (name, ws.total_params)
    has_mtp = any(c.name == "mtp" for c in ws.components)
    if has_mtp:
        assert ws.main_params < ws.total_params       # mtp 排除
    else:
        assert ws.main_params == ws.total_params


@pytest.mark.parametrize("name", ["qwen3.8", "qwen4", "kimi-latest"])
def test_example_models_memory_and_estimate(name):
    cfg = _load_example(name)
    m = extract_model_meta(cfg)
    p = profile(m, FrameworkConfig(tp_size=8))
    gpu = get_gpu("h200")
    mem = compute_memory(p, m, FrameworkConfig(tp_size=8), gpu)
    comp = compute_estimate(p, m, FrameworkConfig(tp_size=8), gpu,
                            CpuOverheadSpec(), InferConfig(2048, 512))
    assert mem.weights_gb > 0 and mem.kv_cache_gb > 0
    assert comp.prefill_flops > 0 and comp.tpot_ms > 0


@pytest.mark.parametrize("yaml_name", ["analyze_qwen3_8", "analyze_qwen4", "analyze_kimi"])
def test_example_models_end_to_end(tmp_path, yaml_name):
    from llmsim.cli.main import main
    cfg = Path(f"examples/{yaml_name}.yaml")
    out = tmp_path / yaml_name
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    payload = json.loads((out / "report.json").read_text())
    assert payload["model"]["weights"]["total_params"] > 0
    assert not (out / "graph.json").exists()          # base profile 无结构图
