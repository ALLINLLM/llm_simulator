from llmsim.sim.engine import run_analysis, analysis_to_dict, issue_levels
from llmsim.sim.config import FrameworkConfig, InferConfig
from llmsim.backends import get_gpu, CpuOverheadSpec
from llmsim.model.metadata import ModelMeta


def meta():
    m = ModelMeta(architecture="RForCausalLM", model_type="r",
                  num_hidden_layers=1, hidden_size=64, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, intermediate_size=256,
                  vocab_size=1000, max_position_embeddings=512)
    m.n_params = 50_000
    return m


def test_run_analysis_fields():
    a = run_analysis(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(),
                     InferConfig(32, 16))
    assert a.memory.total_gb > 0 and a.compute.ttft_s > 0
    assert isinstance(a.warnings, list)


def test_analysis_to_dict():
    a = run_analysis(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(),
                     InferConfig(32, 16))
    d = analysis_to_dict(a)
    assert "memory" in d and "compute" in d and "gpu" in d


def test_issue_levels():
    from llmsim.graph.infershape import ValidationIssue
    counts = issue_levels([ValidationIssue("error", "a", "m"),
                           ValidationIssue("info", "b", "n")])
    assert counts["error"] == 1 and counts["info"] == 1 and counts["warn"] == 0
