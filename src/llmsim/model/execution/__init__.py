"""阶段上下文、建图、形状推断与校验。统计实现统一放在 statistics。"""
from .context import DECODE, PREFILL, ExecutionContext
from .inference import (
    ValidationIssue, execution_graph, infer_shapes, infer_step, prepare_graph_input, run_validation,
)
from .phase import PhaseModel

__all__ = [
    'DECODE', 'PREFILL', 'ExecutionContext', 'PhaseModel', 'ValidationIssue',
    'execution_graph', 'infer_shapes', 'infer_step', 'prepare_graph_input', 'run_validation',
]
