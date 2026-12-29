"""计算图 IR：Graph / TensorSpec 与 producer-consumer 拓扑装配。

Graph 是三层 IR 的最外层容器（Graph → ModelSpec → DecodeLayerSpec → LayerSpec），
内部持有 ModelMeta + ModelSpec，并把算子的输入/输出名回填到 TensorSpec 上，
供 infershape / dump / sim 各子系统共用。
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..metadata.attributes import ModelMeta
from ..metadata.dtypes import DTYPE_BYTES

if TYPE_CHECKING:
    from .spec import ModelSpec
    from ..operators import OperatorSpec
    from ..operators.expert_load import ExpertLoad


@dataclass
class TensorSpec:
    """图上单个张量的静态信息（名字/dtype/shape/数据流上下游）。"""

    name: str
    dtype: str = "bf16"
    shape: list = field(default_factory=list)
    producer: str | None = None
    consumers: list[str] = field(default_factory=list)
    static: bool = False # False表示激活张量， True表示权重张量

    expert_load: ExpertLoad | None = None  # TopK 索引（无 EP）或 Dispatch 输出

    @property
    def effective_pairs(self) -> float | None:
        return self.expert_load.effective_pairs if self.expert_load else None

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
    prefill: bool = field(default=True, init=False)

    def validate_weight_layout(self, par):
        """阶段切换、显存估算都不能复用其他投影/FFN 分组的权重。"""
        if par is not None and par.tp_size != self.tp_size:
            raise ValueError('改变 TP 需要重新构建投影和 FFN 权重')
        if par and self.spec.parallel and par.attention_tp_size != self.spec.parallel.attention_tp_size:
            raise ValueError('改变 Attention TP 需要重新构建投影权重')
        if par and self.spec.parallel and par.ep_size != self.spec.parallel.ep_size:
            raise ValueError('改变 EP 需要重新构建专家权重')

    def for_phase(self, *, prefill: bool, parallel=None) -> Graph:
        """从同一份 TP 权重创建独立的阶段视图，不改写原图或重复切分权重。"""
        from .parallel import validate_parallel

        par = parallel or self.spec.parallel
        if par:
            validate_parallel(self.meta, par)
        self.validate_weight_layout(par)
        g = copy(self)
        g.prefill = prefill
        g.spec = copy(self.spec)
        g.spec.parallel = par
        g.spec.prefill = prefill
        g.spec.decode_layers = [block.for_phase(prefill=prefill, parallel=par)
                                for block in self.spec.decode_layers]
        g.spec.sequence_layout = None
        g.spec.step = None
        g.spec.boundaries = {}
        g.relink_activations()
        return g

    def relink_activations(self):
        """阶段或布局改变后重建边，不继承旧分片、路由统计或静态权重的消费者。"""
        self.spec.tensors = {name: copy(t) for name, t in self.tensors.items() if t.static}
        for tensor in self.tensors.values():
            tensor.consumers = []
        link_tensors(self)

    def __post_init__(self):
        if not self.num_layers:
            self.num_layers = self.meta.num_hidden_layers
        # generate weight_stats
        self.spec.generate_weight_stats(self.meta)
        link_tensors(self)

    @property
    def operators(self) -> "list[OperatorSpec]":
        # ModelSpec 每次重新展开算子；从本阶段的张量恢复统计，不写入共享 Layer。
        ops = self.spec.operators
        for op in ops:
            op.bind_runtime(self.tensors, self.spec.step)
        return ops

    @property
    def tensors(self) -> dict:
        return self.spec.tensors

    def tensor(self, name: str) -> TensorSpec:
        return self.spec.tensors[name]


def link_tensors(graph: "Graph") -> None:
    """一次性地在 spec.tensors 上回填 producer/consumers（Task 5 review 条件 3）。

    遍历算子的 input/output 命名：输出名记为该算子产生的 tensor（producer），
    输入名记为该算子的消费者。graph.json 不再输出 producer:null/consumers:[]。
    """
    tensors = graph.tensors
    for op in graph.operators:
        for index, out_name in enumerate(op.outputs):
            t = tensors.setdefault(out_name, TensorSpec(name=out_name))
            t.producer = op.name
            t.dtype = op.output_dtype(index)
        for inp_name in op.inputs:
            t = tensors.setdefault(inp_name, TensorSpec(name=inp_name))
            if op.name not in t.consumers:
                t.consumers.append(op.name)
