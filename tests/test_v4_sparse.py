"""V4/V4.1 滑窗与路由：按真实阶段图检查边，按逻辑层检查工作量。"""
from collections import Counter

import pytest

from llmsim.config import FrameworkConfig
from llmsim.model.execution import ExecutionContext, execution_graph
from llmsim.model.metadata import load_meta, resolve_model
from llmsim.model.models.base import create_archprofile_obj
from llmsim.model.statistics import ModelWork, operator_stats


@pytest.fixture(scope='module', params=['deepseek-v4', 'deepseek-v41'])
def meta(request):
    return load_meta(resolve_model(f'examples/models/{request.param}', sources=('local',)))


@pytest.fixture(scope='module', params=[True, False], ids=['prefill', 'decode'])
def views(meta, request):
    fw = FrameworkConfig(tp_size=8, ep_size=8, pp_size=4)
    prefill = request.param
    step = ExecutionContext.create(fw.parallel, prefill=prefill, batch=4 if prefill else 64,
                                   width=2048 if prefill else 1, kv=2048 if prefill else 2304)
    return [execution_graph(create_archprofile_obj(meta, fw, expand=expand).graph, step)
            for expand in (False, True)]


@pytest.fixture(scope='module', params=[0, 1], ids=['folded', 'expanded'])
def view(views, request):
    return views[request.param]


def test_folded_moe_routing_and_work(views):
    work = []
    for graph in views:
        rows = list(operator_stats(graph))
        routes = Counter()
        for op in rows:
            # 排除滑窗和索引器的 Top-K，只统计专家路由。
            if op.op_type == 'hash_moe_router' or (op.op_type == 'topk' and 'moe_topk' in op.name):
                routes[op.pp_stage, op.op_type] += op.calls
        assert routes == {(0, 'hash_moe_router'): 3, (0, 'topk'): 13, (1, 'topk'): 16,
                          (2, 'topk'): 15, (3, 'topk'): 14}
        work.append(ModelWork.aggregate(rows))
    assert work[0] == work[1]


@pytest.fixture(scope='module')
def windows(view):
    # 不能用名字做字典：重复拼接同名，PP 还可能重命名其输出。
    blocks = []
    for group in view.spec.operator_groups():
        for attn in group:
            if attn.op_type == 'sparse_mla':
                rope, = [op for op in group if 'mla_swa_rotary_' in op.name]
                blocks.append((group, rope, attn))
    # PP 可拆分折叠块；每个主干块应有一条滑窗路径，MTP 不计入。
    main = [block for block in view.spec.decode_layers if block.layer_type in view.meta.layer_types]
    assert len(blocks) == len(main)
    assert sum(block.num_layers for block in main) == view.meta.num_hidden_layers
    return blocks


def test_query_consumes_rotated_slice(view, windows):
    for group, rope, attn in windows:
        split, = [op for op in group if 'mla_q_norm_split_' in op.name]
        concat, = [op for op in group if 'concat_q_' in op.name]
        nope, raw = split.outputs
        rotated = rope.outputs[0]
        assert rope.inputs[1] == raw
        assert view.tensor(raw).consumers == [rope.name]
        assert view.tensor(rotated).producer == rope.name
        assert view.tensor(rotated).consumers == [concat.name]
        assert concat.inputs == [nope, rotated]
        assert concat.outputs == [attn.inputs[0]]
        assert view.tensor(attn.inputs[0]).producer == concat.name
        assert view.tensor(attn.inputs[0]).consumers == [attn.name]


def test_window_single_producer_and_shared_kv(view, windows):
    for group, rope, attn in windows:
        split, = [op for op in group if 'q_split_' in op.name]
        concat, = [op for op in group if 'swa_concat_k_' in op.name]
        topk, = [op for op in group if 'compute_swa_indice_' in op.name]
        _, nope, raw = split.outputs
        rotated = rope.outputs[1]
        assert rope.inputs[2] == raw
        assert view.tensor(raw).consumers == [rope.name]
        assert view.tensor(rotated).producer == rope.name
        assert view.tensor(rotated).consumers == [concat.name]
        assert concat.inputs == [nope, rotated]
        k, = concat.outputs
        assert [op.name for op in group if k in op.outputs] == [concat.name]
        assert view.tensor(k).producer == concat.name
        assert topk.inputs == [k]
        assert attn.inputs[3:5] == topk.outputs
        if view.prefill:
            assert set(view.tensor(k).consumers) == {topk.name, attn.name}
            assert attn.inputs[1:3] == [k, k]
        else:
            # Decode 先恢复历史 KV 视图；当前 token 的 K 仍只拼接一次。
            layout, = [op for op in group if op.op_type == 'context_kv_layout' and k in op.inputs]
            assert set(view.tensor(k).consumers) == {topk.name, layout.name}
            k_full, v_full = layout.outputs
            assert view.tensor(k_full).producer == layout.name
            assert view.tensor(v_full).producer == layout.name
            assert view.tensor(k_full).consumers == [attn.name]
            assert view.tensor(v_full).consumers == [attn.name]
            assert attn.inputs[1:3] == [k_full, v_full]


def test_window_concat_work(view, windows):
    step, meta = view.spec.step, view.meta
    rows = list(operator_stats(view))
    heads = meta.num_attention_heads // view.spec.parallel.attention_tp_size
    for name, width in [('concat_q_', heads * meta.head_dim), ('swa_concat_k_', meta.head_dim)]:
        ops = [op for op in rows if name in op.name]
        assert len(ops) == len(windows)
        work = ModelWork.aggregate(ops)
        assert work.calls == meta.num_hidden_layers * step.repeats
        # 两个 BF16 切片共读一个完整宽度，拼接结果再写一次；不读历史 KV。
        assert work.hbm == work.calls * step.batch * step.width * width * 2 * 2
        assert work.flops == work.wire == 0
