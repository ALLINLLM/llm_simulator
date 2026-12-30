"""阶段图计数、PP 传输配对和算子工作量聚合。"""
from ..execution.inference import execution_graph, graph_for_stats


def operator_stats(g, *, repeats=None, quant_override=None):
    """按本次模型拓扑展开计数；仅相邻 PP 段中同一负载的两端共享一次传输。"""
    from ..operators.work import measure

    if repeats is None:
        repeats = g.spec.step.repeats if g.spec.step else 1
    stage, pending = 0, {}
    for op in g.operators:
        stage = op.attrs.get('pp_stage', stage)
        calls = repeats * (1 if g.expanded else int(op.attrs.get('num_layers') or 1))
        paired = None
        if op.kernel == 'send':
            pending[stage + 1, tuple(op.outputs), calls] = op.name
        elif op.kernel == 'receive':
            paired = pending.pop((stage, tuple(op.inputs), calls), None)
        yield measure(op, g.tensors, calls=calls, stage=stage, paired_send=paired,
                      quant_override=quant_override)


def execution_stats(model, step, fw):
    """统计固定阶段模型的一次执行；兼容直接传入 Graph 的模型层调用。"""
    if hasattr(model, 'bind_step'):
        view = model.bind_step(step, fw.parallel_for(prefill=step.prefill))
    else:
        view = execution_graph(model, step, fw.parallel_for(prefill=step.prefill))
    return operator_stats(view, quant_override=fw.quant if fw.quant_explicit else None)


def graph_flops_by_kind(g, *, tokens=1, kv_len=None):
    """按算子类别汇总阶段图中已经切分的单卡 FLOPs。"""
    g = graph_for_stats(g, 1, max(1, tokens), kv_len)
    result = {}
    for work in operator_stats(g):
        result[work.kind] = result.get(work.kind, 0.0) + work.flops
    result['total'] = sum(result.values())
    return result


def compute_flops_graph(g, *, tokens=1, kv_len=None):
    return graph_flops_by_kind(g, tokens=tokens, kv_len=kv_len)['total']


def memory_traffic_graph(g, *, batch=1, seq=512, kv_len=None):
    g = graph_for_stats(g, max(batch, 1), max(seq, 1), kv_len)
    return int(sum(w.hbm for w in operator_stats(g)))
