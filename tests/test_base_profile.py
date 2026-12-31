"""R28：BaseArchProfile——通用模型参数化评估，不做模型结构搭建。

仅凭 config.json 超参解析估算：参数量/激活/权重显存/KV/FLOPs；
spec/graph 恒为 None，analyze 全流程可用（graph dump 跳过）。
"""
import json
from pathlib import Path

import pytest

from llmsim.backends import get_gpu
from llmsim.config.config import FrameworkConfig, InferConfig, SimConfig
from llmsim.model.metadata import ModelMeta, extract_model_meta
from llmsim.model.models import get_profile
from llmsim.model.models.base import BaseArchProfile
from llmsim.sim.compute import compute_estimate
from llmsim.sim.memory import compute_memory
from llmsim.sim.workload import schedule
from llmsim.model.statistics import step_work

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


def test_analytic_ep_shards_only_experts_across_pcp():
    cfg = dict(GLM_MOE, kv_lora_rank=16)
    fw = FrameworkConfig(tp_size=2, pcp_size=2, ep_size=4)
    prof = profile(cfg, fw)
    ws = prof.weight_stats
    expert = next(c.bytes for c in ws.components if c.name == 'routed_experts')
    expected = (ws.total_bytes - expert) / 2 + expert / 4
    assert compute_memory(prof, prof.meta, fw, get_gpu('h200')).weights_gb == pytest.approx(expected / 1e9)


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


def test_flop_components_prefill_and_decode():
    p = profile(LLAMA)
    ws = p.weight_stats
    dense_active = ws.active_excl_embed
    lm = next(c.params for c in ws.components if c.name == "lm_head")
    s, kv = 64, 128
    matmul = 2.0 * (dense_active + lm) * s
    attn = 2 * 4.0 * s * s * 8 * 16
    assert sum(p.flop_components(s, tp=1, ep=1)) == pytest.approx(matmul + attn)
    dec = 2.0 * (dense_active + lm) + 2 * 4.0 * 1 * kv * 8 * 16
    assert sum(p.flop_components(1, kv_len=kv, tp=1, ep=1)) == pytest.approx(dec)


@pytest.mark.parametrize('framework,pcp,dcp,q_pre,h_pre,h_dec,kv_dec', [
    ('vllm', 1, 4, 17, 2, 8, 33),
    ('sglang', 1, 4, 17, 2, 8, 33),
    ('sglang', 2, 1, 9, 4, 4, 129),
])
def test_analytic_attention_phase_layout(framework, pcp, dcp, q_pre, h_pre, h_dec, kv_dec):
    fw = FrameworkConfig(framework=framework, tp_size=4, pcp_size=pcp, dcp_size=dcp)
    p = profile(dict(LLAMA, num_key_value_heads=1), fw)
    for tokens, kv, expected in [(17, None, 2 * 4 * q_pre * 17 * h_pre * 16),
                                 (1, 129, 2 * 4 * kv_dec * h_dec * 16)]:
        linear, attention = p.flop_components(tokens, kv_len=kv)
        assert linear > 0 and attention == expected


def test_analytic_calibration_only_changes_time():
    p = profile(LLAMA)
    fw = p.framework_conf
    gpu = get_gpu('h200')
    infer = InferConfig(17, 8)
    def estimate(coef):
        sc = SimConfig(framework=fw, infer=infer)
        sc.calibration.update(attention_coef=coef, framework_utilization={'vllm': 1.0})
        return compute_estimate(p, sc, gpu)

    full, half = estimate(1), estimate(.5)
    assert full.prefill_batch_flops == half.prefill_batch_flops
    assert full.decode_flops_per_token == half.decode_flops_per_token
    prefill_step = next(step for step in schedule(fw, infer, SimConfig(framework=fw, infer=infer).calibration)
                         if step.phase == 'Prefill')
    attention = step_work(p, fw, prefill_step).attention_flops
    saved = attention / (2 * gpu.effective_tflops(fw.quant) * 1e12)
    assert full.prefill_time_s - half.prefill_time_s == pytest.approx(saved, abs=1e-18)


def test_sglang_analytic_projection_replication():
    fw = FrameworkConfig(framework='sglang', tp_size=4, pcp_size=2)
    cp = profile(LLAMA, fw)
    base = profile(LLAMA, FrameworkConfig(framework='sglang', tp_size=4))
    # 2 层，每层 4 个 128×128 矩阵，按 TP2 而非 TP4 切分；不增加 FFN 或 Norm。
    matrices = 2 * 4 * 128 * 128
    extra_bytes = matrices * (1 / 2 - 1 / 4) * 2
    gpu = get_gpu('h200')
    delta = (compute_memory(cp, cp.meta, fw, gpu).weights_gb
             - compute_memory(base, base.meta, base.framework_conf, gpu).weights_gb)
    assert delta * 1e9 == pytest.approx(extra_bytes)
    for s, kv, q in [(16, None, 8), (17, None, 9), (1, 129, 1)]:
        diff = cp.flop_components(s, kv)[0] - base.flop_components(s, kv)[0]
        assert diff == 2 * matrices * (q / 2 - s / 4)


def test_flop_components_tp_ep_scaling():
    """dense/lm ÷tp、attention ÷tp；experts ÷ep（ep==1 时随 MoE 层内 TP 切分）。"""
    p = profile(GLM_MOE)
    serial = sum(p.flop_components(64, tp=1, ep=1))
    tp8 = sum(p.flop_components(64, tp=8, ep=1))
    assert tp8 < serial
    assert tp8 == pytest.approx(serial / 8)   # 全部份额 ÷tp
    ep8 = sum(p.flop_components(64, tp=8, ep=8))
    assert ep8 == pytest.approx(tp8)          # experts ÷ep=8 与 ÷tp=8（回退）等价
    ep_only = sum(p.flop_components(64, tp=1, ep=8))
    assert ep_only < serial                   # experts ÷ep，dense/attn 不切分
    assert ep_only > tp8                      # dense/attn 仍全量，仅 experts ÷8


def test_compute_memory_and_estimate_work_without_graph():
    m = extract_model_meta(LLAMA)
    p = profile(m, FrameworkConfig(tp_size=2))
    gpu = get_gpu("h200")
    mem = compute_memory(p, m, FrameworkConfig(tp_size=2), gpu)
    assert mem.weights_gb > 0 and mem.kv_cache_gb > 0 and mem.cards_needed >= 1
    comp = compute_estimate(p, SimConfig(framework=p.framework_conf, infer=InferConfig(64, 32)), gpu)
    assert comp.prefill_flops > 0 and comp.decode_flops_per_token > 0
    assert comp.ttft_s > 0 and comp.tpot_ms > 0


def test_worker_engine_end_to_end(tmp_path, capsys):
    """analyze 全流程：base 模型跳过 graph dump，报告完整。"""
    from llmsim.cli.main import main
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(LLAMA))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"model: \"{d}\"\nhardware: {{backend: h200}}\n"
        "framework: {name: vllm, parallel: {tp_size: 2}, quant: bf16}\n"
        "infer: {input_tokens: 64, output_tokens: 32}\n")
    out = tmp_path / "out"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    assert "[weights]" in capsys.readouterr().out
    assert not any((out / name).exists() for name in ("report.txt", "report.json", "report.yaml",
                                                       "graph.json", "graph.dot", "model.json"))


def test_infershape_subcommand_reports_unavailable(tmp_path):
    from llmsim.cli.main import main
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(LLAMA))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"model: \"{d}\"\nhardware: {{backend: h200}}\n"
        "framework: {name: vllm, parallel: {tp_size: 1}, quant: bf16}\n"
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
    comp = compute_estimate(p, SimConfig(framework=p.framework_conf, infer=InferConfig(2048, 512)), gpu)
    assert mem.weights_gb > 0 and mem.kv_cache_gb > 0
    assert comp.prefill_flops > 0 and comp.tpot_ms > 0


@pytest.mark.parametrize("yaml_name", ["analyze_qwen3_8", "analyze_qwen4", "analyze_kimi"])
def test_example_models_end_to_end(tmp_path, yaml_name, capsys):
    from llmsim.cli.main import main
    cfg = Path(f"examples/{yaml_name}.yaml")
    out = tmp_path / yaml_name
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    assert "[weights]" in capsys.readouterr().out
    assert not any((out / name).exists() for name in ("report.txt", "report.json", "report.yaml",
                                                       "graph.json", "graph.dot", "model.json"))


def test_analytic_expert_work_is_based_on_pool_demand():
    independent = profile(GLM_MOE, FrameworkConfig(tp_size=2, dp_size=4, ep_size=2))
    shared = profile(GLM_MOE, FrameworkConfig(tp_size=2, dp_size=4, ep_size=8))
    # 满批时每卡有效任务相同，驻留的专家数不同；尾批只计实际分发的任务。
    assert sum(shared.flop_components(1)) == sum(independent.flop_components(1))
    expert = next(c.active_params for c in shared.weight_stats.components if c.name == 'routed_experts')
    partial = sum(shared.flop_components(1, pool_requests_per_local=5 / 2))
    assert sum(shared.flop_components(1)) - partial == 2 * expert * (4 - 5 / 2) / 8
