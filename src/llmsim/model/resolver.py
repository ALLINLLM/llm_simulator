from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .metadata import ModelMeta, extract_model_meta
from ..util.io import OptionalDependencyError

CONFIG_NAME = "config.json"


class ModelResolveError(RuntimeError):
    pass


@dataclass
class ResolvedModel:
    source: str
    model_id: str
    model_dir: Path
    config: dict

    @property
    def config_path(self) -> Path:
        return self.model_dir / CONFIG_NAME


def _load_config_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ModelResolveError(f"failed to read {path}: {e}") from e


def _local_candidates(model: str) -> list[Path]:
    p = Path(model)
    out: list[Path] = []
    if p.is_file() and p.name == CONFIG_NAME:
        out.append(p.parent)
    if p.is_dir():
        if (p / CONFIG_NAME).is_file():
            out.append(p)
        for sub in p.rglob(CONFIG_NAME):
            out.append(sub.parent)
    return out


def _resolve_local(model: str) -> ResolvedModel | None:
    for d in _local_candidates(model):
        try:
            cfg = _load_config_json(d / CONFIG_NAME)
        except ModelResolveError:
            continue
        return ResolvedModel(source="local", model_id=model, model_dir=d, config=cfg)
    return None


def _resolve_huggingface(model: str, cache_dir: Path | None) -> ResolvedModel | None:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError  # type: ignore
    except ImportError as e:
        raise OptionalDependencyError(
            "huggingface_hub is not installed; install with [hub] extra") from e
    try:
        path = hf_hub_download(repo_id=model, filename=CONFIG_NAME,
                               cache_dir=str(cache_dir) if cache_dir else None)
    except (RepositoryNotFoundError, GatedRepoError):
        return None
    except OSError as e:
        raise ModelResolveError(f"huggingface download failed: {e}") from e
    path = Path(path)
    return ResolvedModel(source="huggingface", model_id=model,
                         model_dir=path.parent, config=_load_config_json(path))


def _resolve_modelscope(model: str, cache_dir: Path | None) -> ResolvedModel | None:
    try:
        from modelscope import snapshot_download  # type: ignore
    except ImportError as e:
        raise OptionalDependencyError(
            "modelscope is not installed; install with [modelscope] extra") from e
    try:
        d = snapshot_download(model_id=model, allow_file_pattern=CONFIG_NAME,
                              cache_dir=str(cache_dir) if cache_dir else None)
    except Exception as e:  # noqa: BLE001 - modelscope raises broad types
        msg = str(e).lower()
        if "not exist" in msg or "not found" in msg:
            return None
        raise ModelResolveError(f"modelscope download failed: {e}") from e
    path = Path(str(d))
    return ResolvedModel(source="modelscope", model_id=model, model_dir=path,
                         config=_load_config_json(path / CONFIG_NAME))


def resolve_model(model: str, *, sources: tuple = ("local", "huggingface", "modelscope"),
                  cache_dir: str | Path | None = None,
                  config_only: bool = True) -> ResolvedModel:
    cache = Path(cache_dir) if cache_dir else None
    handlers = {
        "local": lambda: _resolve_local(model),
        "huggingface": lambda: _resolve_huggingface(model, cache),
        "modelscope": lambda: _resolve_modelscope(model, cache),
    }
    last_err: Exception | None = None
    for src in sources:
        try:
            r = handlers[src]()
        except OptionalDependencyError:
            raise
        except ModelResolveError as e:
            last_err = e
            continue
        if r is not None:
            return r
    raise ModelResolveError(
        f"could not resolve model '{model}' via {sources}"
        + (f": {last_err}" if last_err else ""))


def load_meta(resolved: ResolvedModel) -> ModelMeta:
    return extract_model_meta(resolved.config, config_path=str(resolved.config_path))
