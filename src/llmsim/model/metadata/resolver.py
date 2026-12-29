"""模型路径解析：本地目录 → HuggingFace → ModelScope 依次兜底。

建模只需要 config.json（架构超参 + quantization_config），远端源仅下载该
文件、不拉全量权重；依赖包缺失抛 OptionalDependencyError，未命中返回 None
交由下一来源继续。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .attributes import ModelMeta
from .parser import extract_model_meta
from ...util import OptionalDependencyError

CONFIG_NAME = "config.json"


class ModelResolveError(RuntimeError):
    pass


@dataclass
class ResolvedModel:
    """解析结果：来源标签 + 含 config.json 的目录 + 已加载的配置字典。"""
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
    """本地路径 → 可能含 config.json 的目录列表（支持目录、config.json 文件
    与目录递归查找三种形态）。"""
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
    """HF Hub 仅下载 config.json；repo 不存在或为 gated 时返回 None（交兜底源）。"""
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
    """ModelScope 快照下载 allow_file_pattern 限定为 config.json；
    repo 不存在返回 None，其余异常统一包为 ModelResolveError。"""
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
    """按 sources 顺序逐源解析，返回首个命中结果；全部未命中抛 ModelResolveError。

    每个源只取 config.json（hf_hub_download(filename=CONFIG_NAME) /
    snapshot_download(allow_file_pattern=CONFIG_NAME) 硬编码），单源下载/读取
    失败记录后继续尝试下一源，缺可选依赖则直接抛出。
    """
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
    """解析结果 → ModelMeta（extract_model_meta 的薄封装）。"""
    return extract_model_meta(resolved.config, config_path=str(resolved.config_path))
