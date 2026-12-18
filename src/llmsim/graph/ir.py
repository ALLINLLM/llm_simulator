"""计算图 IR：Graph / TensorSpec 与 producer-consumer 拓扑装配。

Graph 是三层 IR 的最外层容器（Graph → ModelSpec → DecodeLayerSpec → LayerSpec），
内部持有 ModelMeta + ModelSpec，并把算子的输入/输出名回填到 TensorSpec 上，
供 infershape / dump / sim 各子系统共用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..model.metadata import ModelMeta
from ..comm.quant import DTYPE_BYTES

if TYPE_CHECKING:
    from ..model.modelspec import ModelSpec
    from ..model.operators import OperatorSpec


@dataclass
class TensorSpec:
    """图上单个张量的静态信息（名字/dtype/shape/数据流上下游）。"""

    name: str
    dtype: str = "bf16"
    shape: list = field(default_factory=list)
    producer: str | None = None
    consumers: list[str] = field(default_factory=list)
    static: bool = False # False表示激活张量， True表示权重张量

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
class Graph:
    """计算图容器：算子与张量的顶层 IR。

    构造时即派生 weight_stats（权重显存/FLOPs/激活参数的单一来源）并完成
    producer/consumer 链接；expanded=False 表示折叠图，decode 层按
    num_layers 计数而非逐层展开。
    """

    meta: ModelMeta
    spec: "ModelSpec"
    tp_size: int = 1
    expanded: bool = False
    num_layers: int = 0
    certainty: str = "template"

    def __post_init__(self):
        if not self.num_layers:
            self.num_layers = self.meta.num_hidden_layers
        # generate weight_stats
        self.spec.generate_weight_stats(self.meta)
        link_tensors(self)

    @property
    def operators(self) -> "list[OperatorSpec]":
        return self.spec.operators

    @property
    def tensors(self) -> dict:
        return self.spec.tensors

    def tensor(self, name: str) -> TensorSpec:
        return self.spec.tensors[name]

    def topo_operators(self) -> "list[OperatorSpec]":
        return list(self.spec.operators)


def link_tensors(graph: "Graph") -> None:
    """一次性地在 spec.tensors 上回填 producer/consumers（Task 5 review 条件 3）。

    遍历算子的 input/output 命名：输出名记为该算子产生的 tensor（producer），
    输入名记为该算子的消费者。graph.json 不再输出 producer:null/consumers:[]。
    """
    tensors = graph.tensors
    for op in graph.operators:
        for out_name in op.outputs:
            t = tensors.setdefault(out_name, TensorSpec(name=out_name))
            t.producer = op.name
            if op.kernel == "quant":
                # QuantOp 输出：(x_quant 按 quant_dtype, x_scale 恒 fp32)
                t.dtype = (str(op.attrs.get("quant_dtype") or "fp8")
                           if out_name == op.outputs[0] else "fp32")
        for inp_name in op.inputs:
            t = tensors.setdefault(inp_name, TensorSpec(name=inp_name))
            if op.name not in t.consumers:
                t.consumers.append(op.name)
