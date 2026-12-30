"""按执行上下文建立阶段图，驱动形状推导和结构校验。"""
from __future__ import annotations

from dataclasses import dataclass

from ..structure.ir import Graph, TensorSpec
from .context import ExecutionContext


@dataclass
class ValidationIssue:
    """单条结构核查结果：error（口径错误）/ warn（信息未落位）/ info。"""

    level: str  # error | warn | info
    op: str
    message: str


def _set_shape(g: Graph, name: str, shape: list) -> None:
    t = g.tensors.setdefault(name, TensorSpec(name=name))
    t.shape = [int(d) for d in shape]


def _tensor_shape(g: Graph, name: str) -> list:
    tensor = g.tensors.get(name)
    if tensor is None or not tensor.shape:
        raise RuntimeError(f'张量 {name} 的输入形状尚未确定')
    return tensor.shape


def _arity_check(op) -> list[ValidationIssue]:
    """按算子声明的期望元数校验（residual_add=2 输入、mla_kv_b=2 输出等）。"""
    issues: list[ValidationIssue] = []
    in_n, out_n = op.arity()
    if in_n is not None and len(op.inputs) != in_n:
        issues.append(ValidationIssue("error", op.name,
                                      f"expected {in_n} inputs, got {len(op.inputs)}"))
    if out_n is not None and len(op.outputs) != out_n:
        issues.append(ValidationIssue("error", op.name,
                                      f"expected {out_n} outputs, got {len(op.outputs)}"))
    return issues


def _touch_outputs(g: Graph, op) -> None:
    """失败路径也把输出 tensor 落位（空 shape），避免下游/导出 KeyError。"""
    for o in op.outputs:
        t = g.tensors.setdefault(o, TensorSpec(name=o))
        if not t.shape:
            t.shape = []


def prepare_graph_input(g: Graph, *, batch: int = 1, seq: int = 512):
    """seq 是全局查询长度；input_ids 保留有效长度，x_pos 对应当前 rank 的位置。"""

    t_in = g.tensors.setdefault("input_ids", TensorSpec(name="input_ids"))
    t_in.shape = [batch, seq]
    t_in.dtype = "int64"

    t_in_pos = g.tensors.setdefault("x_pos", TensorSpec(name="x_pos", dtype="int64", shape=[batch, seq]))
    par = g.spec.parallel
    t_in_pos.shape = [batch, par.local_query_length(seq) if g.prefill and par else seq]
    t_in_pos.dtype = "int64"


def infer_shapes(g: Graph, *, batch: int = 1, seq: int = 512, pool_batch: int | None = None,
                 kv_len: int | None = None) -> list[ValidationIssue]:
    """输入全局查询宽度、累计 KV 长度及本批活跃请求；只在模型内派生本地长度。"""
    step = ExecutionContext.create(g.spec.parallel, prefill=g.prefill, batch=batch, width=seq,
                                   kv=kv_len, pool_batch=pool_batch)
    return infer_step(g, step)


def infer_step(g, step):
    from ..layers.parallel.sequence import SequenceLayout

    if g.prefill != step.prefill:
        raise ValueError('执行阶段与模型视图不一致')
    batch, seq = step.batch, step.width
    g.spec.bind_step(g.meta, step)
    g.relink_activations()
    issues = _infer_pass(g, batch, seq)
    if not issues:
        g.spec.sequence_layout = SequenceLayout.select(g.spec)
        if g.spec.sequence_layout is not None:
            g.relink_activations()
            issues = _infer_pass(g, batch, seq)
    return issues + run_validation(g)


def _infer_pass(g, batch, seq):
    issues: list[ValidationIssue] = []
    prepare_graph_input(g=g, batch=batch, seq=seq)

    for op in g.operators:
        ar = _arity_check(op)
        if ar:
            issues += ar
            _touch_outputs(g, op)
            continue
        try:
            in_shapes = [_tensor_shape(g, n) for n in op.inputs]
            out_shapes = op.infer_shapes(in_shapes)
        except Exception as exc:  # noqa: BLE001
            issues.append(ValidationIssue("error", op.name,
                                          f"infer_shapes failed: {exc}"))
            _touch_outputs(g, op)
            continue
        if len(out_shapes) != len(op.outputs):
            issues.append(ValidationIssue(
                "error", op.name,
                f"expected {len(op.outputs)} outputs, got {len(out_shapes)}"))
            _touch_outputs(g, op)
            continue
        for n, shp in zip(op.outputs, out_shapes):
            if shp is None:
                continue
            _set_shape(g, n, shp)
            g.tensor(n).expert_load = op.output_load(n, shp, g.spec.step)
    return issues


def execution_graph(graph, step, parallel=None):
    """为固定阶段模型创建一次执行视图。

    Worker/PhaseModel 路径要求 graph 与 step 阶段一致；直接使用旧式单图
    API 时，首次跨阶段调用会在模型层物化目标阶段，避免统计工具失效。
    """
    if graph.prefill != step.prefill:
        graph = graph.for_phase(prefill=step.prefill, parallel=parallel)
    g = graph.for_step(step, parallel=parallel)
    for issue in infer_step(g, step):
        if issue.level == 'error':
            raise ValueError(f'{step.phase} {issue.op}: {issue.message}')
    return g


def _graph_is_shaped(g: Graph) -> bool:
    """graph 是否已跑过一次 infer_shapes（所有 tensor 均有非空 shape；
    weight 张量构建时即带静态 shape，不能作为已 infer 的证据）。"""
    return all(bool(t.shape) for t in g.tensors.values())


def graph_for_stats(g, batch, seq, kv_len):
    """指定历史长度时构建 Decode 视图，否则沿用已推形状的阶段图。"""
    if kv_len is not None:
        previous = g.spec.step
        if previous and not g.prefill and previous.global_kv == kv_len:
            return g
        if previous and not g.prefill:
            batch = previous.batch
        step = ExecutionContext.create(g.spec.parallel, prefill=False, batch=batch, width=1, kv=kv_len,
                                       pool_batch=previous.pool_batch if previous and not g.prefill else None)
        # 低层 graph_for_stats 仍接受单张 Prefill Graph 的历史调用；正式
        # Worker/Sim 路径传入固定阶段模型，不会在导出阶段选择阶段。
        if g.prefill:
            g = g.for_phase(prefill=False, parallel=g.spec.parallel)
        return execution_graph(g, step)
    if not _graph_is_shaped(g):
        infer_shapes(g, batch=batch, seq=seq if g.prefill else 1)
    return g


def run_validation(g: Graph) -> list[ValidationIssue]:
    """单卡结构核查：输入/输出是否落位（warn）+ 已落位 shape 与算子重算
    shape 是否一致（error）。重算失败不在此处报——主流程 infer_shapes 已记。"""
    issues: list[ValidationIssue] = []
    for op in g.operators:
        for inp in op.inputs:
            t = g.tensors.get(inp)
            if t is None or not t.shape:
                issues.append(ValidationIssue("warn", op.name,
                              f"input '{inp}' unresolved"))
        for out_name in op.outputs:
            t = g.tensors.get(out_name)
            if t is not None and not t.shape:
                issues.append(ValidationIssue("warn", op.name,
                              f"output '{out_name}' unresolved"))
        # 形状一致性（强校验）：已落位 shape 与算子重算 shape 不符 → error
        try:
            in_shapes = [_tensor_shape(g, n) for n in op.inputs]
        except RuntimeError:
            continue
        try:
            out_shapes = op.infer_shapes(in_shapes)
        except Exception:  # noqa: BLE001 — shape 错误由 infer_shapes 主流程报
            continue
        for name, shp in zip(op.outputs, out_shapes):
            if shp is None:
                continue
            t = g.tensors.get(name)
            if t is not None and t.shape and [int(d) for d in t.shape] != [int(d) for d in shp]:
                issues.append(ValidationIssue("error", op.name,
                              f"output '{name}' shape {t.shape} != inferred {shp}"))
    return issues
