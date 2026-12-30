"""模型语义回归：从模型独立取数，再核对消费者，不以计时结果反推工作量。"""
import ast
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from llmsim.graph.dump import graph_to_dict
from llmsim.model.execution import execution_graph
from llmsim.model.operators import create_operator
from llmsim.model.operators.communication_operator import CommOp
from llmsim.model.statistics import model_capacity, operator_stats
from llmsim.model.structure import LayoutError
from llmsim.profile import build_profile
from llmsim.sim.workload import schedule
from llmsim.worker.worker import SIMWorker


def worker(tmp_path, model='deepseek-v32', **parallel):
    cfg = yaml.safe_load(Path('examples/analyze_cp.yaml').read_text())
    cfg['model'] = str(Path('examples/models', model).resolve())
    cfg['framework']['name'] = parallel.pop('framework', 'vllm')
    cfg['framework']['parallel'] = dict(tp_size=4, **parallel)
    path = tmp_path / 'scenario.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return SIMWorker(path, None, None, False)


def test_all_cp_edges_and_stats_are_owned_by_model(tmp_path):
    found = set()
    for w in (worker(tmp_path, pcp_size=4, dcp_size=16), worker(tmp_path, dcp_size=4),
              worker(tmp_path, 'deepseek-v3', dcp_size=4, pp_size=2),
              worker(tmp_path, framework='sglang', pcp_size=2)):
        phase_models = w.archprofile_obj.phase_models
        before = {
            phase: graph_to_dict(model.graph)
            for phase, model in phase_models.items()
            if model.graph is not None
        }
        fw = w.sc.framework
        fw.chunked_prefill.chunk_size_tokens = 512
        w.sc.infer.input_tokens = 1025
        w.sc.calibration = dict(w.sc.calibration, attention_coef=1.7, parallel={'gather_coef': 2.5})
        phases = build_profile(w)
        for phase in phases:
            expected = []
            for step in schedule(w.sc.framework, w.sc.infer, w.sc.calibration):
                if phase.phase != step.phase:
                    continue
                graph = phase_models[step.phase].graph
                view = execution_graph(graph, step, fw.parallel)
                for op in view.operators:
                    if op.attrs.get('context_parallel'):
                        found.add(op.op_type)
                        assert isinstance(op, CommOp)
                        for name in op.outputs:
                            assert view.tensor(name).producer == op.name
                            assert view.tensor(name).consumers
                    if op.kernel == 'receive':
                        for name in op.outputs:
                            assert view.tensor(name).producer == op.name
                            assert view.tensor(name).consumers
                    if op.op_type == 'pcp_kv_gather' and fw.framework == 'vllm':
                        producers = {o.name: o for o in view.operators}
                        source = op.inputs[0]
                        assert producers[view.tensor(source).producer].op_type == 'concat'
                    if op.kernel == 'mqa_logists':
                        # Prefill 不再借用 DCP 的 KV 分片长度；PCP 只切当前查询行。
                        assert view.tensor(op.outputs[0]).shape[-1] == step.kv
                expected.extend(operator_stats(view, repeats=step.repeats))
            for op, cost in zip(expected, phase.rows, strict=True):
                assert (op.name, op.inputs, op.outputs, op.calls) == (cost.name, cost.inputs, cost.outputs, cost.calls)
                assert (op.flops, op.hbm, op.wire) == (cost.flops, cost.hbm, cost.wire)
            assert phase.work.flops == sum(r.flops for r in expected)
            assert phase.work.wire == sum(r.wire for r in expected if r.paired_send is None)
        assert all(
            graph_to_dict(model.graph) == before[phase]
            for phase, model in phase_models.items()
            if model.graph is not None
        )
    assert found == {'pcp_index_k_gather', 'pcp_kv_gather', 'pcp_ffn_gather',
                     'pcp_hidden_gather', 'dcp_topk_gather', 'dcp_q_gather', 'dcp_lse_gather',
                     'dcp_output_merge', 'dcp_output_scatter'}


def test_prefill_pcp_gathers_after_mla_and_indexer_concat(tmp_path):
    w = worker(tmp_path, 'deepseek-v32', pcp_size=4, dcp_size=4)
    step = w.phase_steps['Prefill'][0]
    view = execution_graph(w.archprofile_obj.phase_model('Prefill').graph, step,
                           w.sc.framework.parallel)
    ops = view.operators
    assert not any(op.op_type.startswith('dcp_') for op in ops)
    producers = {op.name: op for op in ops}
    gathers = {op.op_type: op for op in ops
               if op.op_type in ('pcp_index_k_gather', 'pcp_kv_gather')}
    assert set(gathers) == {'pcp_index_k_gather', 'pcp_kv_gather'}
    for gather in gathers.values():
        assert len(gather.inputs) == 1
        source = gather.inputs[0]
        assert producers[view.tensor(source).producer].op_type == 'concat'
        index = ops.index(gather)
        assert index == 0 or ops[index - 1].op_type != 'context_payload'
    layouts = [op for op in ops if op.op_type == 'context_kv_layout']
    assert layouts and all(len(op.inputs) == 1 for op in layouts)
    assert all(op.inputs[0].endswith('_full') for op in layouts)
    mla_layouts = [op for op in layouts if len(op.outputs) == 2]
    assert mla_layouts
    for layout in mla_layouts:
        attn = next(op for op in ops if layout.outputs[0] in op.inputs)
        assert layout.outputs[1] in attn.inputs


@pytest.mark.parametrize('scenario', ['shared_ep', 'parallel', 'qwen', 'cp'])
def test_sim_consumes_real_batches_with_or_without_profile(scenario):
    w = SIMWorker(f'examples/analyze_{scenario}.yaml', None, None, False)
    w.sc.calibration = dict(w.sc.calibration, attention_coef=1.5, parallel={'gather_coef': 1.0})
    phases = build_profile(w)
    pre, dec = phases
    detailed = w.run_analysis(phases=phases).compute
    fallback = w.run_analysis(phases=[]).compute
    for result in (detailed, fallback):
        assert result.prefill_batch_flops == pre.work.flops
        assert result.decode_flops_per_token * result.decode_batch == pytest.approx(dec.work.flops)
    bw = w.sc.hardware.link_bandwidth(w.gpu)
    assert fallback.comm_time_s == pytest.approx((pre.work.wire + dec.work.wire) / (bw * 1e9))
    assert detailed.comm_time_s == pytest.approx(sum(p.link_ms for p in phases) / 1000)
    if scenario == 'shared_ep':
        dispatch = next(r for r in dec.rows if r.kernel == 'dispatch')
        assert dispatch.expert_load.pool_tokens == 5
        assert dispatch.expert_load.effective_pairs == 5 * 9 / 8


def test_no_matched_sp_no_capacity_discount(tmp_path):
    w = worker(tmp_path, 'deepseek-v4')
    fw = w.sc.framework
    base, enabled = [model_capacity(w.archprofile_obj, replace(fw, enable_sp=flag), w.sc.calibration)
                     for flag in (False, True)]
    assert enabled.per_card_detail['sp_size'] == 1
    assert base.activation_gb == enabled.activation_gb > 0


def test_profile_and_construction_reject_same_layout(tmp_path):
    w = worker(tmp_path, 'deepseek-v4')
    arch = w.archprofile_obj
    fw = replace(w.sc.framework, tp_size=3)
    w.sc.framework = fw
    for check in (lambda: arch.validate_parallel(w.meta, fw.parallel), lambda: type(arch)(w.meta, fw),
                  lambda: build_profile(w)):
        with pytest.raises(LayoutError) as err:
            check()
        assert err.value.reason == 'tp_divisibility'


@pytest.mark.parametrize('op_type,factor', [('rmsnorm', 4), ('layernorm', 7), ('gelu', 8),
                                            ('silu_mul', 5), ('softmax', 5), ('quant', 3)])
def test_operator_local_work(op_type, factor):
    op = create_operator('op', op_type, outputs=['y'])
    assert op.infer_flops([[2, 5, 32 if op_type == 'silu_mul' else 16]]) == 2 * 5 * 16 * factor


def test_embedding_reads_selected_rows_and_ids():
    op = create_operator('lookup', 'embedding')
    assert op.infer_memory([[3, 7], [10000, 128]], ['int64', 'fp8'], [[3, 7, 128]], ['bf16']) == 21 * (8 + 128 * 3)


def test_external_consumers_do_not_construct_or_measure_operators():
    """禁止在 Model 外补算/改图；导出器可以读取图，调度与计时可以调用模型接口。"""
    root = Path(__file__).parents[1] / 'src' / 'llmsim'
    forbidden = {'create_operator', 'infer_shapes', 'infer_memory', 'infer_flops', 'infer_traffic',
                 'link_tensors', 'relink_activations', 'op_specs', 'bind_runtime'}
    violations = []
    for file in root.rglob('*.py'):
        if file.relative_to(root).parts[0] == 'model':
            continue
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Call):
                target = node.func
                name = getattr(target, 'attr', None) or getattr(target, 'id', None)
                if name in forbidden:
                    violations.append((file.name, node.lineno, name))
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                if node.attr in {'shape', 'tensors', 'operators', 'sub_layers', 'sequence_layout'}:
                    violations.append((file.name, node.lineno, node.attr))
    assert not violations


def test_training_hbm_calibration_changes_timing_not_model_work():
    base = SIMWorker('examples/search.yaml', None, None, False)
    lab = SIMWorker('docs/training/lab/scene.yaml', None, None, False)
    assert lab.sc.hardware.calibration.hbm_utilization == base.sc.hardware.calibration.hbm_utilization / 2
    assert lab.sc.calibration == base.sc.calibration
    assert graph_to_dict(base.archprofile_obj.graph) == graph_to_dict(lab.archprofile_obj.graph)
    first, second = build_profile(base), build_profile(lab)
    assert [p.work for p in first] == [p.work for p in second]
    assert second[1].e2e_ms > first[1].e2e_ms
    assert base.run_analysis(first).memory == lab.run_analysis(second).memory
