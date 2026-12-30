import pytest

from helpers import build_graph, make_profile, spec_stats
from llmsim.model.execution import infer_shapes
from llmsim.model.metadata import extract_model_meta
from llmsim.model.models import get_profile

V41 = {
    "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
    "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
    "num_experts_per_tok": 6, "num_nextn_predict_layers": 1,
    "q_lora_rank": 1536, "index_topk": 512, "index_n_heads": 64,
    "index_head_dim": 128, "o_groups": 16, "o_lora_rank": 1024,
    "hc_mult": 4,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
}


def test_v41_routes_to_own_profile():
    prof = get_profile(V41)
    assert prof.family == "deepseek_v41"
    assert get_profile({"model_type": "deepseek_v41"}) is prof


def test_v41_default_schedule_and_compression():
    m = extract_model_meta(V41)
    assert m.sliding_window == 256
    assert m.compress_rates == {"compressed_sparse_attention": 2,
                               "heavily_compressed_attention": 256}
    assert m.layer_types[:3] == ["sliding_attention"] * 3
    assert "compressed_sparse_attention" in m.layer_types
    assert "heavily_compressed_attention" in m.layer_types
    assert m.arch_family == "deepseek_v41"


def test_v41_config_overrides_defaults():
    cfg = dict(V41, num_hidden_layers=2, sliding_window=192,
               compress_rates={"compressed_sparse_attention": 8,
                               "heavily_compressed_attention": 64},
               layer_types=["sliding_attention", "compressed_sparse_attention"])
    m = extract_model_meta(cfg)
    assert m.sliding_window == 192
    assert m.compress_rates == {"compressed_sparse_attention": 8,
                                "heavily_compressed_attention": 64}
    assert m.layer_types == ["sliding_attention", "compressed_sparse_attention"]


def test_v41_effective_context():
    # 直接检查模型实际装配出的三种 Attention，而不是测试一套重复的模型公式。
    graph = make_profile(extract_model_meta(V41)).graph
    sizes = {}
    for block in graph.spec.decode_layers:
        for op in block.operators:
            if op.kernel == 'attention':
                sizes[block.layer_type] = op.effective_context(
                    8192, ratio=op.attrs['ratio'], window=op.attrs['window'], topk=op.attrs.get('index_topk'))
    assert sizes == {'sliding_attention': 256, 'compressed_sparse_attention': 512,
                     'heavily_compressed_attention': 32}


def test_v41_graph_infers_clean_and_totals():
    m = extract_model_meta(V41)
    g = make_profile(m, tp_size=2).graph
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    ws = spec_stats(m)
    assert ws.total_params > 0
    names = {c.name for c in ws.components}
    assert {"attention", "mhc", "compressor_csa", "compressor_hca",
            "routed_experts", "mtp", "embed", "lm_head"} <= names
    routed = next(c for c in ws.components if c.name == "routed_experts")
    assert routed.dtype == "fp4"


def test_v41_mtp_excluded_from_main():
    ws = spec_stats(extract_model_meta(V41))
    assert ws.main_params == sum(c.params for c in ws.components if c.name != "mtp")
    assert ws.total_params > ws.main_params


def test_v41_offline_example_analyze(tmp_path, capsys):
    from pathlib import Path
    from llmsim.cli.main import main
    cfg = Path("examples/analyze_deepseek_v41.yaml")
    out = tmp_path / "v41"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    assert "[weights]" in capsys.readouterr().out
    assert not (out / "report.json").exists()
    assert (out / "prefill/model.json").exists() and (out / "decode/model.json").exists()
