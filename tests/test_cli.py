import json

from llmsim.cli.main import main
from llmsim.util import dump_yaml

CFG = {
    "model": "__PLACEHOLDER__",
    "hardware": {"backend": "h200", "cpu": {"us_per_token_cpu": 1.0}},
    "framework": {"name": "vllm",
                  "chunked_prefill": {"enabled": True, "chunk_size_tokens": 256},
                  "parallel": {"tp_size": 1}},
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


def test_analyze_writes_outputs(tmp_path, capsys):
    cfg = make_cfg(tmp_path, _write_local_model(tmp_path))
    out = tmp_path / "out"; out.mkdir()
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    assert "llmsim analysis" in capsys.readouterr().out
    assert (out / "prefill/graph.json").exists() and (out / "decode/graph.json").exists()
    assert (out / "prefill/graph.dot").exists() and (out / "decode/model.json").exists()
    assert not any((out / name).exists() for name in ("report.txt", "report.json", "report.yaml",
                                                       "graph.json", "graph.dot", "model.json"))
    assert json.loads((out / "prefill/graph.json").read_text())["tp_size"] == 1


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


def test_cli_hardware_overrides_and_snapshot(tmp_path, capsys):
    cfg = tmp_path / 'scenario.yaml'
    hw = {'backend': 'lab', 'gpu_yaml': 'unused.yaml', 'cpu': {'sched_cost_us_per_step': 99}}
    dump_yaml(dict(CFG, model=str(_write_local_model(tmp_path)), hardware=hw), cfg)
    gpu, cpu = tmp_path / 'gpu.yaml', tmp_path / 'cpu.yaml'
    dump_yaml({'backends': {'lab': {'name': 'Lab Card', 'tflops_bf16': 100,
                                   'mem_bw_gbps': 1000, 'vram_per_card_gb': 80}}}, gpu)
    dump_yaml({'sched_cost_us_per_step': 23}, cpu)
    out = tmp_path / 'out'
    assert main(['analyze', '-c', str(cfg), '-o', str(out), '--gpu-yaml', str(gpu),
                 '--cpu-yaml', str(cpu)]) == 0
    text = capsys.readouterr().out
    snapshot = json.loads((out / 'prefill/model.json').read_text())['hardware']
    assert 'gpu backend: Lab Card' in text
    assert snapshot['backend'] == 'lab' and snapshot['gpu_yaml'] == str(gpu)
    assert snapshot['cpu']['sched_cost_us_per_step'] == 23
    assert snapshot['cpu']['us_per_token_cpu'] == 1
