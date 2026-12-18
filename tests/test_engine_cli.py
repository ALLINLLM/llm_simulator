# tests/test_engine_cli.py
# CLI / report end-to-end tests (deepseek builders landed in Task 9).
import json
from pathlib import Path

import pytest

from llmsim.backends import get_gpu, CpuOverheadSpec
from llmsim.cli.main import main
from llmsim.config.config import FrameworkConfig, InferConfig, SimConfig
from llmsim.model.metadata import extract_model_meta
from llmsim.util.io import (AnalysisResult, analysis_to_dict, report_text)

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


def test_report_text_has_weights_section():
    meta = extract_model_meta(V3)
    fw = SimConfig(backend_name="h200").framework
    fw.quant = meta.quant.method
    gpu = get_gpu("h200")
    prof = meta.model_profile_cls(meta, fw, False)
    from llmsim.sim.memory import compute_memory
    from llmsim.sim.compute import compute_estimate
    mem = compute_memory(prof, meta, fw, gpu)
    comp = compute_estimate(prof, meta, fw, gpu, CpuOverheadSpec(), InferConfig(32, 16))
    res = AnalysisResult(meta=meta, archprofile_obj=prof, gpu=gpu, fw=fw,
                         memory=mem, compute=comp, warnings=[])
    text = report_text(res)
    assert "[weights]" in text and "active_excl_embed" in text
    assert "weights" in analysis_to_dict(res)["model"]


def test_cli_analyze_deepseek_v3_example(tmp_path):
    cfg = Path("examples/analyze_deepseek_v3.yaml")
    out = tmp_path / "v3"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    payload = json.loads((out / "report.json").read_text())
    text = (out / "report.txt").read_text()
    graph = json.loads((out / "graph.json").read_text())
    assert payload["framework"]["quant"] == "fp8"
    # estimate_flops 修复后重测：active_excl_embed 与 prefill flops 为当前实测值
    assert "25,595,599,872 excl embed" in text
    assert "2511.26 TFLOPs" in text
    # 算子名现为 stage 前缀 + name + 层/quant/kernel 后缀，按 op_type 断言
    assert any(op["op_type"] == "mla_q_a" for op in graph["operators"])
    # spec weight_stats 为每卡口径（tp/ep 切分体现在 spec 权重维度上），
    # 与 CLI 同一套 spec 聚合口径（yaml: tp=8 ep=8）比较 total_params
    fw_cfg = FrameworkConfig(tp_size=8, ep_size=8)
    prof = extract_model_meta(V3).model_profile_cls(extract_model_meta(V3), fw_cfg, False)
    assert prof.spec.weight_stats.total_params == \
        payload["model"]["weights"]["total_params"]


def test_analyze_mixed_dtype_smoke(tmp_path, capsys):
    cfg = Path("examples/analyze_mixed_dtype.yaml")
    out = tmp_path / "md"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    assert "[weights]" in capsys.readouterr().out
    assert "fp8_e4m3" in (out / "report.txt").read_text()
