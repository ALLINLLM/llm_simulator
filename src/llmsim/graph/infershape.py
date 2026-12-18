"""图级形状推断与逐算子 FLOPs / 访存量累计。

infer_shapes 驱动每个 OperatorSpec.infer_shapes 并把输出 shape 写回
g.tensors；compute_flops_graph / memory_traffic_graph 在此之上给出
单卡口径的计算/访存评估，run_validation 做结构核查（元数、shape 一致性）。
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import Graph, TensorSpec
from ..model.operators import OperatorSpec, _ops_dtype_for


@dataclass
class ValidationIssue:
    """单条结构核查结果：error（口径错误）/ warn（信息未落位）/ info。"""

    level: str  # error | warn | info
    op: str
    message: str


Issue = ValidationIssue


def _set_shape(g: Graph, name: str, shape: list) -> None:
    t = g.tensors.setdefault(name, TensorSpec(name=name))
    t.shape = [int(d) for d in shape]


def _tensor_shape(g: Graph, name: str, batch: int, seq: int, issues: list[ValidationIssue]=None) -> list:
    """取已落位的输入 shape；缺失即抛错（batch/seq 兜底参数已不参与推断）。"""
    t = g.tensors.get(name)
    if t.shape not in ([], None):
        return t.shape
    else:
        raise RuntimeError(f"current t:{t} not get relative shape info!, issues error: {issues}")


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
    """落位图入口张量：input_ids 按 [batch, seq] int64，位置编码 x_pos 同形。"""

    t_in = g.tensors.setdefault("input_ids", TensorSpec(name="input_ids"))
    t_in.shape = [batch, seq]
    t_in.dtype = "int64"
    
    t_in_pos = g.tensors.setdefault("x_pos", TensorSpec(name="x_pos", dtype="int64", shape=[batch, seq]))
    t_in_pos.shape = [batch, seq]
    t_in_pos.dtype = "int64"
    

def infer_shapes(g: Graph, *, batch: int = 1, seq: int = 512) -> list[ValidationIssue]:
    """驱动器：逐个算子调用 OperatorSpec.infer_shapes 并把输出写回 g.tensors。"""
    tp = max(g.tp_size, 1)  # noqa: F841  保留供未来 per-op 缩放
    issues: list[ValidationIssue] = []
    
    # prepare graph input
    prepare_graph_input(g=g, batch=batch, seq=seq)
    
    for op in g.operators:
        ar = _arity_check(op)
        if ar:
            issues += ar
            _touch_outputs(g, op)
            continue
        in_shapes = [_tensor_shape(g, n, batch, seq, issues) for n in op.inputs]
        try:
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
    issues += run_validation(g)
    return issues


def _graph_is_shaped(g: Graph) -> bool:
    """graph 是否已跑过一次 infer_shapes（所有 tensor 均有非空 shape；
    weight 张量构建时即带静态 shape，不能作为已 infer 的证据）。"""
    return all(bool(t.shape) for t in g.tensors.values())


def _ensure_shapes(g: Graph, batch: int, seq: int) -> None:
    """对 fresh graph（engine 每次分析都新建）先跑 infer_shapes，以免
    空 shape 令 matmul 的 K=A[-1] 为 0 → FLOPs/访存 全零。"""
    if not _graph_is_shaped(g):
        infer_shapes(g, batch=int(batch), seq=max(int(seq), 1))


def _op_flops(op, in_shapes, tokens, kv_len, tp: int, ep: int, expanded: bool) -> float:
    """单算子 FLOPs：折叠图按 attrs num_layers 展开。

    并行缩放已由建图时的权重/形状切分承担（单卡口径），此处不再重复除；
    tp/ep 参数仅为调用方兼容占位。
    """
    f = op.infer_flops(in_shapes, ctx={"tokens": tokens, "kv_len": kv_len})
    if not expanded:
        f *= int(op.attrs.get("num_layers") or 1)
    return float(f)


def compute_flops_graph(g: Graph, *, tokens: int = 1, kv_len: int | None = None,
                        tp: int = 1, ep: int = 1) -> float:
    """逐算子累计 FLOPs（单卡口径——并行缩放由建图时的权重切分承担，
    tp/ep 参数为调用方兼容占位，不在图驱动路径重复除）。

    折叠图（expand=False）的 decode-layer 算子按 attrs["num_layers"] 展开计数。
    fresh graph 自动先 infer_shapes（engine 每次分析图都是新建的）。
    """
    tokens = max(int(tokens), 1)
    tp = max(int(tp), 1)
    ep = max(int(ep), 1)
    _ensure_shapes(g, 1, tokens)
    total = 0.0
    for op in g.operators:
        in_shapes = [_tensor_shape(g, n, 1, tokens) for n in op.inputs]
        total += _op_flops(op, in_shapes, tokens, kv_len, tp, ep, g.expanded)
    return float(total)


def graph_flops_by_kind(g: Graph, *, tokens: int = 1, kv_len: int | None = None,
                        tp: int = 1, ep: int = 1) -> dict[str, float]:
    """compute_flops_graph 的按 ops_dtype 分解版（+ "total"），供 attention 校准。"""
    tokens = max(int(tokens), 1)
    tp = max(int(tp), 1)
    ep = max(int(ep), 1)
    _ensure_shapes(g, 1, tokens)
    out: dict[str, float] = {}
    total = 0.0
    for op in g.operators:
        in_shapes = [_tensor_shape(g, n, 1, tokens) for n in op.inputs]
        f = _op_flops(op, in_shapes, tokens, kv_len, tp, ep, g.expanded)
        kind = _ops_dtype_for(op.ops_dtype)  # 实例持 raw kernel（细粒度 op_type），归类到 10 类
        out[kind] = out.get(kind, 0.0) + f
        total += f
    out["total"] = float(total)
    return out


def memory_traffic_graph(g: Graph, *, batch: int = 1, seq: int = 512,
                         kv_len: int | None = None) -> int:
    """R19：逐算子访存量（读入+读权重+写出）累计；折叠图按 num_layers 展开。"""
    _ensure_shapes(g, max(int(batch), 1), max(int(seq), 1))
    total = 0.0
    for op in g.operators:
        in_shapes = [_tensor_shape(g, n, batch, seq) for n in op.inputs]
        in_dtypes = [g.tensors[n].dtype if n in g.tensors else "bf16" for n in op.inputs]
        out_shapes = [g.tensors[n].shape if n in g.tensors and g.tensors[n].shape
                      else [batch, seq, 0] for n in op.outputs]
        out_dtypes = [g.tensors[n].dtype if n in g.tensors else "bf16" for n in op.outputs]
        f = op.infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)
        if not g.expanded:
            f *= int(op.attrs.get("num_layers") or 1)
        total += f
    return int(total)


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
            in_shapes = [_tensor_shape(g, n, 1, 1, issues) for n in op.inputs]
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
