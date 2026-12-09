from __future__ import annotations

from pathlib import Path
import re

from .ir import Graph
from llmsim.util.io import dataclass_dict, dump_json as _dump_json


def graph_to_dict(graph: Graph, issues=None) -> dict:
    ops = []
    for op in graph.operators:
        ops.append({
            "name": op.name,
            "op_type": op.op_type,
            "inputs": [{"name": i, "shape": list(graph.tensors[i].shape),
                        "dtype": graph.tensors[i].dtype} for i in op.inputs],
            "outputs": [{"name": o, "shape": list(graph.tensors[o].shape),
                         "dtype": graph.tensors[o].dtype} for o in op.outputs],
            "attrs": op.attrs,
            "layer": op.layer,
            "certainty": op.certainty,
        })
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


def write_spec(outdir, graph: Graph, hardware=None, sampling=None, parallel=None) -> Path:
    from ..model.modelspec import dump_spec_json
    return _dump_json(dump_spec_json(graph.spec, parallel=parallel, hardware=hardware,
                                     sampling=sampling, num_layers=graph.num_layers),
                      Path(outdir) / "model.json")


def dump_dot(graph: Graph, out_dir) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "graph.dot"

    n_layers = graph.num_layers
    fold = None
    if not graph.expanded and n_layers and n_layers > 1:
        LAYER_RE = re.compile(r"^layer\d+$")
        detail = [o for o in graph.operators if LAYER_RE.match(o.layer)]
        if detail:
            exit_op = detail[-1]
            last_layerid = int(re.search(r"\d+", exit_op.layer).group(0))
            idx = graph.operators.index(exit_op)
            enter_op = graph.operators[idx + 1] if idx + 1 < len(graph.operators) else None
            if enter_op is not None:
                stream = [t for t in enter_op.inputs
                               if t in graph.tensors and not graph.tensors[t].static]
                if stream is not None:
                    fold = {"n": n_layers, "exit": exit_op.name,
                            "enter": enter_op.name, "stream": stream}

    lines = ["digraph llmsim {"]
    for tname, t in graph.tensors.items():
        shape = "x".join(str(s) for s in t.shape) or "?"
        lines.append(f'  "{tname}" [shape=box, label="{tname}\\n[{shape}] {t.dtype}"];')
    final_name = None
    if fold is not None:
        for stream_i in fold["stream"]:
            t = graph.tensors[stream_i]
            final_name = f'{stream_i}_final'
            shape = "x".join(str(s) for s in t.shape) or "?"
            lines.append(f'  "{final_name}" [shape=box, '
                        f'label="{final_name}\\n[{shape}] {t.dtype}"];')

    for op in graph.operators:
        lines.append(f'  "{op.name}" [label="{op.name}\\n{op.op_type}"];')
        for t in op.inputs:
            if fold is not None and op.name == fold["enter"] and t in fold["stream"]:
                continue
            lines.append(f'  "{t}" -> "{op.name}";')
        for t in op.outputs:
            lines.append(f'  "{op.name}" -> "{t}";')

    if fold is not None:
        collapsed = f'layer_more_{fold["n"]}'
        lines.append(f'  "{collapsed}" [shape=box, style="dashed", '
                     f'label="other layers folded\\nlayer {last_layerid+1}..{fold["n"] - 1} (of {fold["n"]})"];')
        for stream_i in fold["stream"]:
            t = graph.tensors[stream_i]
            final_name = f'{stream_i}_final'
            lines.append(f'  "{stream_i}" -> "{collapsed}";')
            lines.append(f'  "{collapsed}" -> "{final_name}";')
            lines.append(f'  "{final_name}" -> "{fold["enter"]}";')
    lines.append("}")
    path.write_text("\n".join(lines))
    return path
