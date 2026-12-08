from __future__ import annotations

from dataclasses import dataclass

from .ir import Graph, TensorSpec
from ..model.operators import OperatorSpec, _ops_dtype_for


@dataclass
class ValidationIssue:
    level: str  # error | warn | info
    op: str
    message: str


Issue = ValidationIssue


def _set_shape(g: Graph, name: str, shape: list) -> None:
    t = g.tensors.setdefault(name, TensorSpec(name=name))
    t.shape = [int(d) for d in shape]


def _tensor_shape(g: Graph, name: str, batch: int, seq: int) -> list:
    t = g.tensors.get(name)
    if t.shape not in ([], None):
        return t.shape
    else:
        raise RuntimeError(f"current t:{t} not get relative shape info!")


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
        in_shapes = [_tensor_shape(g, n, batch, seq) for n in op.inputs]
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

    并行缩放：MoE 项 ÷ep；row 并行项（o_proj/down_proj/mla_o_proj 等）输入已按
    tp 切分，raw flops 已是每卡口径，不再除；其余项（column/attention/norm/
    activation）÷tp → 每卡口径。
    """
    f = op.infer_flops(in_shapes, ctx={"tokens": tokens, "kv_len": kv_len})
    if not expanded:
        f *= int(op.attrs.get("num_layers") or 1)
    if op.ops_dtype == "moe":
        f /= ep
    elif str(op.attrs.get("tp") or "") != "row":
        f /= tp
    return float(f)


def compute_flops_graph(g: Graph, *, tokens: int = 1, kv_len: int | None = None,
                        tp: int = 1, ep: int = 1) -> float:
    """逐算子累计 FLOPs：非 MoE 项 ÷tp，MoE 项 ÷max(ep,1)（单卡口径）。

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
        kind = _ops_dtype_for(op.ops_dtype)  # 实例持 raw kernel（38），归类到 7 类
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
    for op in g.operators:
        if op.op_type == "qkv_proj":
            t = g.tensors.get(op.outputs[0])
            expect = g.meta.num_attention_heads + 2 * g.meta.num_key_value_heads
            dim = t.shape[-1] if (t and t.shape and t.shape[-1] != "") else None
            if dim is not None and dim % expect != 0:
                issues.append(ValidationIssue("error", op.name,
                              f"qkv last dim {dim} not multiple of heads+2*kvheads ({expect})"))
        if op.op_type == "mla_q_b":
            t = g.tensors.get(op.outputs[0])
            expect = (g.meta.num_attention_heads // g.tp_size) * (
                (g.meta.qk_nope_head_dim or 0) + (g.meta.qk_rope_head_dim or 0))
            if t and t.shape and t.shape[-1] != expect:
                issues.append(ValidationIssue("error", op.name,
                              f"mla q dim {t.shape[-1]} != {expect}"))
    return issues
