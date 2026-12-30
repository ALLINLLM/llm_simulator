# tests/test_engine_cli.py
# CLI / report end-to-end tests (deepseek builders landed in Task 9).
import json
from pathlib import Path

import pytest
import yaml

from llmsim.backends import get_gpu
from llmsim.cli.main import main
from llmsim.config.config import FrameworkConfig, InferConfig, SimConfig
from llmsim.model.metadata import extract_model_meta
from llmsim.report import analysis_to_dict, report_text
from llmsim.sim.analysis import AnalysisResult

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
    fw = FrameworkConfig()
    fw.quant = meta.quant.method
    gpu = get_gpu("h200")
    prof = meta.model_profile_cls(meta, fw, False)
    from llmsim.sim.memory import compute_memory
    from llmsim.sim.compute import compute_estimate
    mem = compute_memory(prof, meta, fw, gpu)
    comp = compute_estimate(prof, SimConfig(framework=fw, infer=InferConfig(32, 16)), gpu)
    res = AnalysisResult(meta=meta, archprofile_obj=prof, gpu=gpu, fw=fw,
                         memory=mem, compute=comp, warnings=[])
    text = report_text(res)
    assert "[weights]" in text and "active_excl_embed" in text
    assert "weights" in analysis_to_dict(res)["model"]


def test_worker_builds_prefill_and_decode_models_before_engine(tmp_path):
    from llmsim.worker.worker import SIMWorker

    worker = SIMWorker(Path("examples/analyze_deepseek_v3.yaml"), None, None, False)
    assert set(worker.archprofile_obj.phase_models) == {"Prefill", "Decode"}
    assert worker.phase_steps["Prefill"] and worker.phase_steps["Decode"]
    assert worker.archprofile_obj.phase_model("Prefill").graph.phase == "Prefill"
    assert worker.archprofile_obj.phase_model("Decode").graph.phase == "Decode"


def test_worker_uses_distinct_phase_parallel_layouts(tmp_path):
    cfg = yaml.safe_load(Path("examples/analyze_parallel.yaml").read_text())
    cfg["framework"]["parallel"] = {
        "tp_size": 4,
        "prefill": {"tp_size": 4, "pp_size": 1},
        "decode": {"tp_size": 2, "dp_size": 2, "pp_size": 1},
    }
    path = tmp_path / "phase-parallel.yaml"
    path.write_text(yaml.safe_dump(cfg))

    from llmsim.worker.worker import SIMWorker
    worker = SIMWorker(path, None, None, False)
    pre = worker.archprofile_obj.phase_model("Prefill").graph
    dec = worker.archprofile_obj.phase_model("Decode").graph
    assert pre.spec.parallel.tp_size == 4
    assert dec.spec.parallel.tp_size == 2
    assert dec.spec.parallel.dp_size == 2
    assert pre.tensor("input_ids").shape != dec.tensor("input_ids").shape


def test_cli_analyze_deepseek_v3_example(tmp_path, capsys):
    cfg = Path("examples/analyze_deepseek_v3.yaml")
    out = tmp_path / "v3"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert not (out / 'report.json').exists()
    assert not (out / 'report.yaml').exists()
    assert not (out / 'report.txt').exists()
    assert not (out / 'graph.json').exists()
    assert not (out / 'graph.dot').exists()
    assert not (out / 'model.json').exists()
    pre = json.loads((out / 'prefill/graph.json').read_text())
    dec = json.loads((out / 'decode/graph.json').read_text())
    assert pre['phase'] == 'prefill' and dec['phase'] == 'decode'
    assert (out / 'prefill/model.json').exists() and (out / 'decode/model.json').exists()
    assert (out / 'prefill/report.json').exists() and (out / 'decode/report.json').exists()
    assert (out / 'prefill/report.yaml').exists() and (out / 'decode/report.yaml').exists()
    assert (out / 'prefill/report.txt').exists() and (out / 'decode/report.txt').exists()
    assert pre['phase'] == 'prefill'
    # 全模型参数不随 TP/EP 改变，Prefill FLOPs 仍为当前布局的单卡工作量。
    assert "682,636,465,152 (main 671,026,404,352)" in text
    assert "36,625,603,584 excl embed" in text
    # 4 条首批 × 25 批，包含向量、在线量化和末位采样工作量。
    assert "2513.72 TFLOPs" in text
    # 算子名现为 stage 前缀 + name + 层/quant/kernel 后缀，按 op_type 断言
    assert any(op["op_type"] == "mla_q_a" for op in pre["operators"])
    # 与串行模型独立对照，不能将 TP8/EP8 的本地驻留量当成模型参数量。
    fw_cfg = FrameworkConfig()
    prof = extract_model_meta(V3).model_profile_cls(extract_model_meta(V3), fw_cfg, False)
    assert prof.spec.weight_stats.total_params == 682_636_465_152


def test_analyze_mixed_dtype_smoke(tmp_path, capsys):
    cfg = Path("examples/analyze_mixed_dtype.yaml")
    out = tmp_path / "md"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "[weights]" in text
    assert "fp8_e4m3" in text
    assert not (out / "report.txt").exists()
