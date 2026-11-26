# tests/test_io.py
from pathlib import Path
from dataclasses import dataclass, field
from llmsim.util.io import (
    load_yaml, dump_yaml, dump_json, dataclass_dict, pkg_config_path,
    format_gb, load_yaml_merge,
)

@dataclass
class Inner:
    a: int = 1

@dataclass
class Outer:
    name: str = "x"
    inner: Inner = field(default_factory=Inner)
    items: list = field(default_factory=lambda: [1, 2])

def test_pkg_config_path():
    p = pkg_config_path("gpu_backends.yaml")
    assert p.exists() and p.suffix == ".yaml"

def test_yaml_roundtrip(tmp_path):
    f = tmp_path / "a.yaml"
    dump_yaml({"k": 1, "n": ["x", "y"]}, f)
    assert load_yaml(f) == {"k": 1, "n": ["x", "y"]}

def test_json_roundtrip(tmp_path):
    f = tmp_path / "b.json"
    dump_json({"k": 2}, f)
    assert load_yaml(f) == {"k": 2}

def test_yaml_merge(tmp_path):
    a = tmp_path / "a.yaml"; b = tmp_path / "b.yaml"
    dump_yaml({"gpu": "a", "x": 1}, a); dump_yaml({"gpu": "b", "y": 2}, b)
    assert load_yaml_merge(a, b) == {"gpu": "b", "x": 1, "y": 2}

def test_dataclass_dict():
    assert dataclass_dict(Outer()) == {"name": "x", "inner": {"a": 1}, "items": [1, 2]}

def test_format_gb():
    assert format_gb(1.0) == "1.00 GB"
    assert format_gb(1.5e-3) == "1.50 MB"
