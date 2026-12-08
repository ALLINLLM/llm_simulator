import json

from llmsim.cli.main import main
from llmsim.util.io import dump_yaml

CFG = {
    "model": "__PLACEHOLDER__",
    "backend": "h200",
    "cpu": {"us_per_token_cpu": 1.0},
    "framework": {"name": "vllm",
                  "chunked_prefill": {"enabled": True, "chunk_size_tokens": 256},
                  "tp_size": 1},
    "infer": {"input_tokens": 32, "output_tokens": 16},
}


def make_cfg(tmp_path, model_dir):
    c = dict(CFG); c["model"] = str(model_dir)
    p = tmp_path / "cfg.yaml"
    dump_yaml(c, p)
    return p


def _write_local_model(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
           "num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 4,
           "intermediate_size": 256, "vocab_size": 1000, "max_position_embeddings": 512,
           "torch_dtype": "bfloat16"}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def test_analyze_writes_outputs(tmp_path):
    cfg = make_cfg(tmp_path, _write_local_model(tmp_path))
    out = tmp_path / "out"; out.mkdir()
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    assert (out / "report.txt").exists() and (out / "graph.json").exists()
    assert (out / "graph.dot").exists() and (out / "model.json").exists()
    assert json.loads((out / "graph.json").read_text())["tp_size"] == 1


def test_infershape_writes(tmp_path):
    cfg = make_cfg(tmp_path, _write_local_model(tmp_path))
    out = tmp_path / "o2"; out.mkdir()
    assert main(["infershape", "-c", str(cfg), "-o", str(out), "--expand"]) == 0
    assert (out / "graph.json").exists()


def test_analyze_has_no_trace_flag(tmp_path):
    cfg = make_cfg(tmp_path, _write_local_model(tmp_path))
    import pytest
    with pytest.raises(SystemExit):
        main(["analyze", "-c", str(cfg), "--trace"])


def test_list_backends():
    assert main(["list-backends"]) == 0


def test_gen_deploy_shell(tmp_path):
    cfg = make_cfg(tmp_path, _write_local_model(tmp_path))
    assert main(["gen-deploy", "-c", str(cfg), "--shell", "-o", str(tmp_path)]) == 0
    assert (tmp_path / "deploy.sh").exists()
