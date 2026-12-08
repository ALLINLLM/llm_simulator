"""Op / Layer / Model registries.

Central catalogs so graph semantics (default dtypes, build templates) are
registry-driven instead of hard-coded trees. Op shape/flops rules live in the
OperatorSpec classes (graph/operators); the op registry is metadata-only,
keyed by the 7 ops_dtype categories.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class LayerEntry:
    layer_type: str
    builder: Callable
    help: str = ""


class LayerRegistry:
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
    def __init__(self):
        self._models: list[tuple[str, object, str]] = []

    def register(self, pattern: str, profile_cls, family: str = "") -> None:
        self._models.append((pattern, profile_cls, family))

    def deregister_all(self) -> None:
        self._models.clear()

    def all(self) -> list[tuple[str, object, str]]:
        return list(self._models)

    def profile_for(self, model_type: str, arch: str = "") -> object | None:
        import re
        for pattern, cls, _fam in self._models:
            if re.match(pattern, model_type) or re.match(pattern, arch):
                return cls.for_type(model_type) if hasattr(cls, "for_type") else cls
        return None


_model_registry = ModelRegistry()


def register_model(pattern: str, profile_cls, family: str = "") -> None:
    _model_registry.register(pattern, profile_cls, family)
