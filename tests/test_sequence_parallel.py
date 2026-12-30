"""不依赖 Profile，在模型图上验证 LayerNorm SP 布局与通信。"""
import pytest

from llmsim.config import FrameworkConfig
from llmsim.graph.dump import graph_to_dict
from llmsim.model.statistics import graph_flops_by_kind, memory_traffic_graph
from llmsim.model.execution import infer_shapes
from llmsim.model.layers.core import _KernelLayer
from llmsim.model.metadata import ModelMeta
from llmsim.model.models.generic import GenericProfile
from llmsim.model.structure import dump_spec_json


def graph(*, framework='vllm', expanded=False, pp=1, enabled=True, threshold=8):
    meta = ModelMeta(architecture='XForCausalLM', model_type='x', num_hidden_layers=4,
                     hidden_size=128, num_attention_heads=8, num_key_value_heads=4,
                     head_dim=16, intermediate_size=512, vocab_size=1024,
                     max_position_embeddings=512)
    fw = FrameworkConfig(framework=framework, tp_size=4, pp_size=pp,
                         enable_sp=enabled, sp_min_tokens=threshold)
    return GenericProfile(meta, fw, expanded).graph


def test_model_owns_sp_edges_shapes_and_dump():
    g = graph()
    assert not infer_shapes(g, batch=2, seq=12)
    ops = g.operators
    i = next(i for i, op in enumerate(ops)
             if op.kernel == 'reducescatter' and i + 1 < len(ops)
             and ops[i + 1].kernel == 'norm' and len(ops[i + 1].inputs) > 2)
    rs, norm, ag, residual_ag = ops[i:i+4]
    assert [op.kernel for op in (rs, norm, ag, residual_ag)] == [
        'reducescatter', 'norm', 'allgather', 'allgather']
    assert all(op.attrs['sp_size'] == 4 and op.attrs['num_layers'] == 4
               for op in (rs, norm, ag, residual_ag))
    assert rs.outputs == norm.inputs[:1]
    assert norm.outputs == ag.inputs + residual_ag.inputs
    assert g.tensor(rs.inputs[0]).shape == g.tensor(ag.outputs[0]).shape == [2, 12, 128]
    assert g.tensor(residual_ag.outputs[0]).shape == [2, 12, 128]
    assert [g.tensor(n).shape for n in norm.inputs] == [[1, 6, 128], [1, 6, 128], [128]]
    assert [g.tensor(n).shape for n in norm.outputs] == [[1, 6, 128], [1, 6, 128]]
    assert not any(op.op_type == 'sp_residual_layout' and op.outputs == ['y_attn_residual']
                   for op in ops)
    assert g.tensor('y_attn_residual').producer == residual_ag.name
    assert g.tensor('gateup_out').shape == [2, 12, 256]
    for op in ops:
        for name in op.inputs:
            t = g.tensor(name)
            assert op.name in t.consumers
            assert t.static or t.producer or name in ('input_ids', 'x_pos')
        for name in op.outputs:
            assert g.tensor(name).producer == op.name
    model = dump_spec_json(g.spec)
    exported = model['embed_ops'] + [o for layer in model['layers'] for o in layer['operators']] + model['lm_head_ops']
    assert [o['name'] for o in exported] == [o['name'] for o in graph_to_dict(g)['operators']]
    assert [o.get('sp_size') for o in exported[i:i+4]] == [4, 4, 4, 4]


def test_sp_shards_embedding_before_norm_and_restores_norm_output():
    g = graph()
    assert not infer_shapes(g, batch=2, seq=12)
    ops = g.operators
    i = next(i for i, op in enumerate(ops)
             if op.kernel == 'reducescatter' and i + 1 < len(ops)
             and ops[i + 1].kernel == 'norm' and len(ops[i + 1].inputs) == 2)
    rs, norm, ag = ops[i:i + 3]
    assert rs.attrs['num_layers'] == 1
    assert norm.attrs['num_layers'] == 4
    assert ag.attrs['num_layers'] == 4
    assert g.tensor(norm.inputs[0]).shape == [1, 6, 128]
    assert g.tensor(norm.outputs[0]).shape == [1, 6, 128]
    assert g.tensor(ag.outputs[0]).shape == [2, 12, 128]


@pytest.mark.parametrize('expanded', [False, True])
def test_pp_preserves_sp_pairs_without_crossing_boundary(expanded):
    g = graph(pp=2, expanded=expanded)
    for view in (g, g.for_phase(prefill=True)):
        assert not infer_shapes(view, batch=2, seq=12)
        ops = view.operators
        # embedding 的首个 AllReduce 也在 Norm 前进入 SP；它只调用一次。
        assert sum(op.attrs['num_layers'] for op in ops if op.kernel == 'reducescatter') == (8 if expanded else 7)
        i = next(i for i, op in enumerate(ops) if op.kernel == 'send')
        assert ops[i+1].kernel == 'receive'
        assert all(view.tensor(n).shape == [2, 12, 128] for n in ops[i].inputs)
        assert all(op.attrs.get('sp_size', 1) == 1 for op in ops[i:i+2])


def test_reinfer_clears_sp_and_leaves_phase_views_independent():
    g = graph()
    assert not infer_shapes(g, batch=2, seq=4)
    first = graph_to_dict(g)
    assert g.spec.sequence_layout is not None
    dec = g.for_phase(prefill=False)
    assert not infer_shapes(dec, batch=8, seq=1)
    rs = next(o for o in dec.operators if o.kernel == 'reducescatter')
    assert dec.tensor(rs.outputs[0]).shape == [1, 2, 128]
    assert dec.tensor('x_post').shape == [8, 1, 128]
    assert graph_to_dict(g) == first
    for batch, seq in [(4, 1), (2, 5)]:  # 阈值不足 / 不可整分
        assert not infer_shapes(g, batch=batch, seq=seq)
        assert g.spec.sequence_layout is None
        assert not any(name.endswith('_sp') for name in g.tensors)
        assert not any(op.kernel == 'reducescatter' for op in g.operators)
        assert g.tensor('attn_out').shape == [batch, seq, 128]
    assert not infer_shapes(g, batch=2, seq=4)
    assert graph_to_dict(g) == first


def test_sglang_decode_and_nonexclusive_edge_keep_tp():
    g = graph(framework='sglang')
    assert not infer_shapes(g, batch=8, seq=1)
    assert g.spec.sequence_layout is not None
    dec = g.for_phase(prefill=False)
    assert not infer_shapes(dec, batch=8, seq=1)
    assert dec.spec.sequence_layout is None
    branch = graph()
    branch.spec.decode_layers[0].add(_KernelLayer('tap', 'io', ['attn_out'], ['tap_out']))
    branch.relink_activations()
    assert not infer_shapes(branch, batch=8, seq=1)
    # 非独占的 post-norm AllReduce 不能做 SP；embedding 前的独立 Norm 配对仍可做 SP。
    assert branch.spec.sequence_layout is not None
    assert sum(op.kernel == 'reducescatter' for op in branch.operators) == 1
    assert branch.tensor('tap_out').shape == [8, 1, 128]


def test_graph_costs_include_local_norm_without_sharding_gemm():
    tp, sp = graph(enabled=False), graph()
    for g in (tp, sp):
        assert not infer_shapes(g, batch=2, seq=12)
    base, local = [graph_flops_by_kind(g, tokens=12) for g in (tp, sp)]
    assert local['matmul'] == base['matmul']
    assert local['norm'] < base['norm']
    assert memory_traffic_graph(sp, batch=2, seq=12) != memory_traffic_graph(tp, batch=2, seq=12)
    assert sp.spec.weight_stats == tp.spec.weight_stats
