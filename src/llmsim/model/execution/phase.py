"""Prefill/Decode 阶段模型：阶段拓扑在模型构建时确定。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .context import DECODE, PREFILL, ExecutionContext

if TYPE_CHECKING:
    from ..structure.ir import Graph
    from .inference import ValidationIssue
from .inference import infer_step, execution_graph


@dataclass
class PhaseModel:
    """一个固定阶段的模型视图。

    phase 只在构建模型时确定；bind_step 只绑定一次运行的 batch、序长和 KV，
    不再负责把 Prefill 图切换成 Decode 图。
    """

    phase: str
    graph: "Graph | None"
    issues: list["ValidationIssue"] = field(default_factory=list)

    @property
    def prefill(self) -> bool:
        return self.phase == PREFILL

    def prepare(self, step: ExecutionContext) -> list:
        if step.phase != self.phase:
            raise ValueError(
                f"阶段模型为 {self.phase}，不能使用 {step.phase} 执行上下文"
            )
        if self.graph is None:
            self.issues = []
        else:
            self.issues = infer_step(self.graph, step)
        return self.issues

    def bind_step(self, step: ExecutionContext, parallel=None):
        """创建当前阶段的一次执行视图；只绑定运行上下文，不改变阶段。"""
        if step.phase != self.phase:
            raise ValueError(
                f"阶段模型为 {self.phase}，不能使用 {step.phase} 执行上下文"
            )
        if self.graph is None:
            return None
        # 允许低层容量/统计 API 调整不改变权重分片的 SP/CP 布局；
        # Worker 正常路径传入的 parallel 与阶段模型配置一致。
        return execution_graph(self.graph, step, parallel or self.graph.spec.parallel)


__all__ = ["PhaseModel", "PREFILL", "DECODE"]
