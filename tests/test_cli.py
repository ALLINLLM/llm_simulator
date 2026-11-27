import json
from llmsim.cli.main import main
from llmsim.util.io import dump_yaml

CFG = {
    "model": "__PLACEHOLDER__",
    "backend": "h200",
    "cpu": {"us_per_token_cpu": 1.0},
    "framework": {"name": "vllm", "chunked_prefill": {"enabled": True, "chunk_size_tokens": 256},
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
    model_dir = _write_local_model(tmp_path)
    cfg = make_cfg(tmp_path, model_dir)
    out = tmp_path / "out"; out.mkdir()
    rc = main(["analyze", "-c", str(cfg), "-o", str(out)])
    assert rc == 0
    assert (out / "report.txt").exists()
    assert (out / "graph.json").exists()
    assert (out / "graph.dot").exists()
    data = json.loads((out / "graph.json").read_text())
    assert data["tp_size"] == 1

def test_infershape_writes(tmp_path):
    model_dir = _write_local_model(tmp_path)
    cfg = make_cfg(tmp_path, model_dir)
    out = tmp_path / "o2"; out.mkdir()
    rc = main(["infershape", "-c", str(cfg), "-o", str(out), "--expand"])
    assert rc == 0 and (out / "graph.json").exists()

def test_list_backends():
    rc = main(["list-backends"])
    assert rc == 0

def test_gen_deploy_shell(tmp_path):
    model_dir = _write_local_model(tmp_path)
    cfg = make_cfg(tmp_path, model_dir)
    rc = main(["gen-deploy", "-c", str(cfg), "--shell", "-o", str(tmp_path)])
    assert rc == 0 and (tmp_path / "deploy.sh").exists()
