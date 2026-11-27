from __future__ import annotations

from dataclasses import dataclass

from .ir import Graph, Operator, TensorSpec

_EXPECTED_INPUTS = {
    "embedding": 1, "rmsnorm": 1, "qkv_proj": 1, "rotary": 1, "attn_reshape": 1,
    "attn_score": 2, "attn_softmax": 1, "attn_v": 2, "attn_concat": 1,
    "o_proj": 1, "residual_add": 2, "silu_mul": 2, "up_proj": 1,
    "gate_proj": 1, "down_proj": 1, "moe_router": 1, "moe_experts": 2,
    "lm_head": 1, "softmax": 1,
}


@dataclass
class ValidationIssue:
    level: str  # error | warn | info
    op: str
    message: str


def _set(g: Graph, name: str, shape: list, dtype: str) -> None:
    t = g.tensors.setdefault(name, TensorSpec(name=name))
    t.shape = list(shape)
    t.dtype = dtype


def _shape(g: Graph, name: str) -> list:
    return g.tensors[name].shape


def infer_shapes(graph: Graph, *, batch: int = 1, seq: int = 512) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    tp = graph.tp_size
    h = graph.meta.hidden_size
    nattn = graph.meta.num_attention_heads
    hd = graph.meta.head_dim
    ih = graph.meta.intermediate_size

    _set(graph, "input_ids", [batch, seq], "int64")
    for op in graph.operators:
        exp = _EXPECTED_INPUTS.get(op.op_type)
        if exp is not None and len(op.inputs) != exp:
            issues.append(ValidationIssue("error", op.name,
                          f"expected {exp} inputs, got {len(op.inputs)}"))
            for o in op.outputs:
                _set(graph, o, [], "bf16")
            continue
        try:
            _apply(graph, op, batch, seq, tp, h, nattn, hd, ih)
        except Exception as e:  # noqa: BLE001
            issues.append(ValidationIssue("error", op.name, f"infer failed: {e}"))
    issues += run_validation(graph)
    return issues


def _apply(graph: Graph, op: Operator, batch, seq, tp, h, nattn, hd, ih) -> None:
    ot = op.op_type
    n_hp = op.attrs.get("num_heads_per_card", nattn // tp)
    n_kvp = op.attrs.get("num_kv_heads_per_card", graph.meta.num_key_value_heads // tp)

    def out(name, shape, dtype="bf16"):
        _set(graph, name, shape, dtype)

    if ot == "embedding":
        out(op.outputs[0], [batch, seq, h])
    elif ot in ("rmsnorm", "rotary", "attn_softmax"):
        out(op.outputs[0], list(_shape(graph, op.inputs[0])))
    elif ot == "qkv_proj":
        out(op.outputs[0], [batch, seq, op.attrs["out_dim_per_card"]])
    elif ot == "attn_reshape":
        out(op.outputs[0], [batch, n_hp, seq, hd])
        out(op.outputs[1], [batch, n_kvp, seq, hd])
        out(op.outputs[2], [batch, n_kvp, seq, hd])
    elif ot == "attn_score":
        out(op.outputs[0], [batch, n_hp, seq, seq])
    elif ot == "attn_v":
        out(op.outputs[0], [batch, n_hp, seq, hd])
    elif ot == "attn_concat":
        out(op.outputs[0], [batch, seq, n_hp * hd])
    elif ot in ("o_proj", "down_proj"):
        out(op.outputs[0], [batch, seq, h])
    elif ot == "residual_add":
        s = _shape(graph, op.inputs[1])
        out(op.outputs[0], list(s))
    elif ot in ("up_proj", "gate_proj"):
        out(op.outputs[0], [batch, seq, op.attrs["out_dim_per_card"]])
    elif ot == "silu_mul":
        out(op.outputs[0], list(_shape(graph, op.inputs[0])))
    elif ot == "moe_router":
        out(op.outputs[0], [batch, seq, op.attrs.get("num_experts_per_card", 0)], "float32")
    elif ot == "moe_experts":
        mi = op.attrs.get("intermediate", ih)
        out(op.outputs[0], [batch, seq, mi // tp])
    elif ot == "lm_head":
        out(op.outputs[0], [batch, seq, op.attrs.get("out_dim_per_card", graph.meta.vocab_size // tp)], "float32")
    elif ot == "softmax":
        out(op.outputs[0], list(_shape(graph, op.inputs[0])), "float32")
    else:
        raise ValueError(f"no infer rule for op_type '{ot}'")


def run_validation(graph: Graph) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for op in graph.operators:
        for inp in op.inputs:
            t = graph.tensors.get(inp)
            if t is None or not t.shape:
                issues.append(ValidationIssue("warn", op.name,
                              f"input '{inp}' unresolved"))
        for out_name in op.outputs:
            t = graph.tensors.get(out_name)
            if t is not None and not t.shape:
                issues.append(ValidationIssue("warn", op.name,
                              f"output '{out_name}' unresolved"))
    for op in graph.operators:
        if op.op_type == "qkv_proj":
            t = graph.tensors.get(op.outputs[0])
            expect = graph.meta.num_attention_heads + 2 * graph.meta.num_key_value_heads
            dim = t.shape[-1] if (t and t.shape and t.shape[-1] != "") else None
            if dim is not None and dim % expect != 0:
                issues.append(ValidationIssue("error", op.name,
                              f"qkv last dim {dim} not multiple of heads+2*kvheads ({expect})"))
    return issues
