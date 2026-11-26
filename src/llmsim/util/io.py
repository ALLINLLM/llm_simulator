from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any


class OptionalDependencyError(RuntimeError):
    """Raised when an optional dependency (hf/modelscope/torch) is not installed."""


def _to_path(p: str | Path) -> Path:
    return Path(p)


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml
    return yaml.safe_load(_to_path(path).read_text())


def load_yaml_merge(*paths: str | Path) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for p in paths:
        merged.update(load_yaml(p))
    return merged


def dump_yaml(obj: dict, path: str | Path) -> Path:
    import yaml
    p = _to_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(obj, sort_keys=False))
    return p


def dump_json(obj: dict, path: str | Path) -> Path:
    p = _to_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def dataclass_dict(obj: Any, depth: int = 0) -> Any:
    if depth > 12:
        return {"__truncated__": True}
    if isinstance(obj, dict):
        return {k: dataclass_dict(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [dataclass_dict(v, depth + 1) for v in obj]
    if isinstance(obj, tuple):
        return [dataclass_dict(v, depth + 1) for v in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: dataclass_dict(v, depth + 1) for k, v in asdict(obj).items()}
    return obj


def pkg_config_path(name: str) -> Path:
    return Path(files("llmsim").joinpath("config", name))  # type: ignore[arg-type]


def format_gb(gb: float) -> str:
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    return f"{gb * 1000:.2f} MB"
