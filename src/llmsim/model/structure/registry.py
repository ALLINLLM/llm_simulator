"""层模板与模型路由注册表。算子按 kernel 注册在 operators.base_operator。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


@dataclass
class LayerEntry:
    layer_type: str
    builder: Callable
    help: str = ""


class LayerRegistry:
    """layer_type → builder 模板表；builder 签名约定为 (meta, tp, li, expand)。"""

    def __init__(self):
        self._builders: dict[str, LayerEntry] = {}

    def register(self, layer_type: str, builder: Callable) -> None:
        self._builders[layer_type] = LayerEntry(layer_type, builder)

    def builder(self, layer_type: str) -> Callable | None:
        entry = self._builders.get(layer_type)
        return entry.builder if entry else None

    def all(self) -> dict[str, LayerEntry]:
        return dict(self._builders)

    def deregister(self, layer_type: str) -> None:
        self._builders.pop(layer_type, None)


_layer_registry = LayerRegistry()


def register_layer(layer_type: str, builder=None):
    """Register a layer template. Usable directly or as a decorator."""

    def deco(f):
        _layer_registry.register(layer_type, f)
        return f

    return deco(builder) if builder is not None else deco


class ModelRegistry:
    """model_type/architecture 正则 → ArchProfile 类的有序匹配表。

    先尝试明确的 model_type，再尝试 architecture，各自按注册顺序匹配。
    通用兜底规则最后执行，不能遮蔽第二个字段。
    """

    def __init__(self):
        self._models: list[tuple[str, object, str]] = []

    def register(self, pattern: str, profile_cls, family: str = "") -> None:
        self._models.append((pattern, profile_cls, family))

    def deregister_all(self) -> None:
        self._models.clear()

    def all(self) -> list[tuple[str, object, str]]:
        return list(self._models)

    def profile_for(self, model_type: str, arch: str = "") -> object | None:
        """匹配结果就是注册的类，不再按另一个字段二次分派。"""
        for value in (model_type, arch):
            if value:
                for pattern, cls, _ in self._models:
                    if pattern != '.*' and re.match(pattern, value):
                        return cls
        return next((cls for pattern, cls, _ in self._models if pattern == '.*'), None)


_model_registry = ModelRegistry()


def register_model(pattern: str, profile_cls, family: str = "") -> None:
    """注册架构匹配规则：pattern 为作用于 model_type/architecture 的正则。"""
    _model_registry.register(pattern, profile_cls, family)
