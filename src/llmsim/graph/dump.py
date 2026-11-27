from __future__ import annotations

from pathlib import Path

from .ir import Graph
from ..util.io import dataclass_dict, dump_json as _dump_json


def graph_to_dict(graph: Graph, issues=None) -> dict:
    ops = []
    for op in graph.operators:
        entry = dataclass_dict(op)
        entry["inputs"] = [{"name": i, "shape": list(graph.tensors[i].shape),
                            "dtype": graph.tensors[i].dtype} for i in op.inputs]
        entry["outputs"] = [{"name": o, "shape": list(graph.tensors[o].shape),
                             "dtype": graph.tensors[o].dtype} for o in op.outputs]
        ops.append(entry)
    tensors = {name: {"shape": list(t.shape), "dtype": t.dtype,
                      "size_kb": t.size_kb, "producer": t.producer,
                      "consumers": list(t.consumers)}
               for name, t in graph.tensors.items()}
    return {
        "model": dataclass_dict(graph.meta),
        "tp_size": graph.tp_size,
        "expanded": graph.expanded,
        "num_layers": graph.num_layers,
        "certainty": graph.certainty,
        "operators": ops,
        "tensors": tensors,
        "issues": [{"level": i.level, "op": i.op, "message": i.message}
                   for i in (issues or [])],
    }


def dump_json(graph: Graph, out_dir, issues=None) -> Path:
    return _dump_json(graph_to_dict(graph, issues), Path(out_dir) / "graph.json")


def dump_dot(graph: Graph, out_dir) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "graph.dot"
    lines = ["digraph llmsim {"]
    for tname, t in graph.tensors.items():
        shape = "x".join(str(s) for s in t.shape) or "?"
        lines.append(f'  "{tname}" [shape=box, label="{tname}\\n[{shape}] {t.dtype}"];')
    for op in graph.operators:
        lines.append(f'  "{op.name}" [label="{op.name}\\n{op.op_type}"];')
        for t in op.inputs:
            lines.append(f'  "{t}" -> "{op.name}";')
        for t in op.outputs:
            lines.append(f'  "{op.name}" -> "{t}";')

    n_layers = graph.num_layers
    if not graph.expanded and n_layers and n_layers > 1:
        detail = [o for o in graph.operators if o.layer == "layer0"]
        if detail:
            exit_op = detail[-1]
            idx = graph.operators.index(exit_op)
            enter_op = graph.operators[idx + 1] if idx + 1 < len(graph.operators) else None
            if enter_op is not None:
                collapsed = f'layer_more_{n_layers}'
                lines.append(f'  "{collapsed}" [shape=box, style="dashed", '
                             f'label="other layers folded\\nlayer 1..{n_layers - 1} (of {n_layers})"];')
                lines.append(f'  "{exit_op.name}" -> "{collapsed}";')
                lines.append(f'  "{collapsed}" -> "{enter_op.name}";')
    lines.append("}")
    path.write_text("\n".join(lines))
    return path
