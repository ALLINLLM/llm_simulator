# tests/test_io.py
from dataclasses import dataclass, field
from llmsim.util import (
    load_yaml, dump_yaml, dump_json, dataclass_dict, load_resource_yaml,
    format_gb,
)

@dataclass
class Inner:
    a: int = 1

@dataclass
class Outer:
    name: str = "x"
    inner: Inner = field(default_factory=Inner)
    items: list = field(default_factory=lambda: [1, 2])

def test_package_calibration_resources_are_distinct():
    hardware = load_resource_yaml('llmsim.backends', 'calibration.yaml')
    policy = load_resource_yaml('llmsim.config', 'calibration.yaml')
    assert hardware.keys().isdisjoint(policy)
    assert hardware['link_latency_us'] == 2 and policy['pp']['util_penalty'] == 0.9

def test_yaml_roundtrip(tmp_path):
    f = tmp_path / "a.yaml"
    dump_yaml({"k": 1, "n": ["x", "y"]}, f)
    assert load_yaml(f) == {"k": 1, "n": ["x", "y"]}

def test_json_roundtrip(tmp_path):
    f = tmp_path / "b.json"
    dump_json({"k": 2}, f)
    assert load_yaml(f) == {"k": 2}

def test_dataclass_dict():
    assert dataclass_dict(Outer()) == {"name": "x", "inner": {"a": 1}, "items": [1, 2]}

def test_format_gb():
    assert format_gb(1.0) == "1.00 GB"
    assert format_gb(1.5e-3) == "1.50 MB"
