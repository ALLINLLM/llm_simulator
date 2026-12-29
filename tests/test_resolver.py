import json

import pytest

from llmsim.model.metadata import resolve_model, load_meta, ModelResolveError
from llmsim.model.metadata import ModelMeta


def _write_llama(tmp_path):
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 128,
        "num_attention_heads": 8, "intermediate_size": 512,
        "vocab_size": 1000, "max_position_embeddings": 512,
        "torch_dtype": "bfloat16",
    }
    d = tmp_path / "llama-mock"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    return d, cfg


def test_resolve_local_dir(tmp_path):
    d, cfg = _write_llama(tmp_path)
    r = resolve_model(str(d))
    assert r.source == "local"
    assert r.config["hidden_size"] == 128
    m = load_meta(r)
    assert isinstance(m, ModelMeta) and m.num_hidden_layers == 2


def test_resolve_local_file_path(tmp_path):
    d, _ = _write_llama(tmp_path)
    r = resolve_model(str(d / "config.json"))
    assert r.source == "local"


def test_resolve_missing_raises(tmp_path):
    with pytest.raises(ModelResolveError):
        resolve_model("nonexistent-ghost-model-xyz", sources=("local",))
