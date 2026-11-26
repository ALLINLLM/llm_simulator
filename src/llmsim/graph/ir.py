from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..model.metadata import DTYPE_BYTES, ModelMeta


@dataclass
class TensorSpec:
    name: str
    dtype: str = "bf16"
    shape: list = field(default_factory=list)
    producer: str | None = None
    consumers: list[str] = field(default_factory=list)

    @property
    def elem_bytes(self) -> float:
        return float(DTYPE_BYTES.get(self.dtype, 2.0))

    @property
    def numel(self) -> int | None:
        if not self.shape:
            return None
        try:
            n = 1
            for d in self.shape:
                n *= int(d)
            return n
        except (TypeError, ValueError):
            return None

    @property
    def size_kb(self) -> float | None:
        n = self.numel
        if n is None:
            return None
        return n * self.elem_bytes / 1024.0


@dataclass
class Operator:
    name: str
    op_type: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    layer: str | None = None
    certainty: str = "template"


@dataclass
class Graph:
    meta: ModelMeta
    tp_size: int = 1
    expanded: bool = False
    operators: list[Operator] = field(default_factory=list)
    tensors: dict[str, TensorSpec] = field(default_factory=dict)
    num_layers: int = 0
    certainty: str = "template"

    def __post_init__(self):
        if not self.num_layers:
            self.num_layers = self.meta.num_hidden_layers

    def add_tensor(self, t: TensorSpec) -> TensorSpec:
        existing = self.tensors.get(t.name)
        if existing is not None:
            return existing
        self.tensors[t.name] = t
        return t

    def add_operator(self, op: Operator) -> None:
        existing_names = {o.name for o in self.operators}
        if op.name in existing_names:
            raise ValueError(f"duplicate operator name: {op.name}")
        self.operators.append(op)
        for out in op.outputs:
            t = self.tensors.get(out)
            if t is not None:
                t.producer = op.name
                if op.name not in t.consumers:
                    t.consumers.append(op.name)
        for i in op.inputs:
            t = self.tensors.get(i)
            if t is not None and op.name not in t.consumers:
                t.consumers.append(op.name)

    def tensor(self, name: str) -> TensorSpec:
        return self.tensors[name]

    def topo_operators(self) -> list[Operator]:
        return list(self.operators)
