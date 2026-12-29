"""计算图导出：graph.json（JSON IR）、graph.dot（可视化）与 model.json（三层语义 IR）。

graph_to_dict 把算子/张量/issues 序列化为可 diff 的 JSON；dump_dot 渲染
数据流方向的 DOT 图，折叠图用虚拟节点表示未展开的其余层。
"""

from __future__ import annotations

from pathlib import Path
import re

from ..model.structure import Graph, dump_spec_json
from ..model.statistics import operator_stats
from llmsim.util import dataclass_dict, dump_json as _dump_json


def graph_to_dict(graph: Graph, issues=None) -> dict:
    """Graph → 可序列化 dict：model 元信息 + 算子/张量（含 shape、dtype、
    producer/consumers）+ 结构核查 issues，是 graph.json 的唯一内容来源。"""
    ops = []
    # 未推图或推图失败时仍能导出结构，不能把缺失统计写成零。
    step = graph.spec.step
    stats = operator_stats(graph) if step and not issues else None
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
        if stats is not None:
            work = next(stats)
            ops[-1]['work'] = dict(calls=work.calls, flops=work.flops, hbm=work.hbm,
                                   wire=work.wire, accounted_wire=work.accounted_wire)
    tensors = {name: {"shape": list(t.shape), "dtype": t.dtype,
                      "size_kb": t.size_kb, "producer": t.producer,
                      "consumers": list(t.consumers)}
               for name, t in graph.tensors.items()}
    return {
        "model": dataclass_dict(graph.meta),
        "tp_size": graph.tp_size,
        "execution": dataclass_dict(step),
        "phase": "prefill" if graph.prefill else "decode",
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
    """dump model.json：按 Graph → ModelSpec → DecodeLayerSpec 三层层级输出，
    附 parallel/hardware/sampling 配置快照。"""
    return _dump_json(dump_spec_json(graph.spec, parallel=parallel, hardware=hardware,
                                     sampling=sampling, num_layers=graph.num_layers),
                      Path(outdir) / "model.json")


def dump_dot(graph: Graph, out_dir) -> Path:
    """导出 graph.dot：箭头沿数据流方向（tensor → 算子 → tensor）。

    折叠图（expand=False）只展开首个 decode layer，其余层画为虚线虚拟节点
    `layer_more_N`，并补 `<stream>_final` 张量把退出层输出接回进入层输入，
    使 DOT 拓扑与真实 N 层循环语义一致。
    """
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
    # 折叠图（mla_dense/mla_moe 等 spec）同名算子会出现多份实例（num_layers
    # 不同、FLOPs 依赖双份展开），dot 渲染按内容去重节点与连线，避免重复边
    seen_nodes: set[str] = set()
    seen_edges: set[tuple[str, str]] = set()

    def node(name: str, label: str) -> None:
        if name in seen_nodes:
            return
        seen_nodes.add(name)
        lines.append(f'  "{name}" [{label}];')

    for tname, t in graph.tensors.items():
        shape = "x".join(str(s) for s in t.shape) or "?"
        node(tname, f'shape=box, label="{tname}\\n[{shape}] {t.dtype}"')
    final_name = None
    if fold is not None:
        for stream_i in fold["stream"]:
            t = graph.tensors[stream_i]
            final_name = f'{stream_i}_final'
            shape = "x".join(str(s) for s in t.shape) or "?"
            node(final_name, f'shape=box, label="{final_name}\\n[{shape}] {t.dtype}"')

    for op in graph.operators:
        node(op.name, f'label="{op.name}\\n{op.op_type}"')
        for t in op.inputs:
            if fold is not None and op.name == fold["enter"] and t in fold["stream"]:
                continue
            if (t, op.name) in seen_edges:
                continue
            seen_edges.add((t, op.name))
            lines.append(f'  "{t}" -> "{op.name}";')
        for t in op.outputs:
            if (op.name, t) in seen_edges:
                continue
            seen_edges.add((op.name, t))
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
