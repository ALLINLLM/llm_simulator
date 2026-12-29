"""MoE 有效计算、权重读取与常驻容量采用不同的计数。"""
from copy import deepcopy
from dataclasses import replace
from math import prod

import pytest
from openpyxl import load_workbook

from llmsim.backends import get_gpu
from llmsim.config.config import BatchConfig, FrameworkConfig, InferConfig, SimConfig
from llmsim.graph.dump import graph_to_dict
from llmsim.model.execution import infer_shapes
from llmsim.model.metadata import extract_model_meta
from llmsim.model.models.base import BaseArchProfile
from llmsim.model.operators import create_operator
from llmsim.model.operators.expert_load import ExpertLoad, expected_active_experts
from llmsim.profile import build_profile, export_profile
from llmsim.sim.compute import compute_estimate
from llmsim.worker.worker import SIMWorker


def test_uniform_hits_count_distinct_experts_not_assignments():
    assert expected_active_experts(8, 2, 0) == 0
    assert expected_active_experts(8, 0, 9) == 0
    assert expected_active_experts(8, 2, 1) == 2
    assert expected_active_experts(8, 2, 2) == pytest.approx(3.5)
    assert expected_active_experts(8, 8, 1) == 8
    assert expected_active_experts(256, 8, 16384) == pytest.approx(256)
    with pytest.raises(ValueError):
        expected_active_experts(2, 3, 1)
    empty = ExpertLoad.uniform(8, 2, 1, 0, 2)
    assert empty.active_experts == empty.effective_pairs == 0
    load = ExpertLoad.uniform(8, 2, 1, 2, 2)
    assert load.resident_experts == 5  # 9 个专家分两卡，空槽不能命中
    assert load.active_routed_experts == pytest.approx(1.75)
    assert load.active_shared_experts == 0.5
    assert load.weight_read_ratio == pytest.approx(2.25 / 5)


@pytest.mark.parametrize('shape', [[6, 16], [3, 2, 16], [1, 3, 2, 16]])
def test_group_gemm_preserves_leading_axes_and_reads_only_hit_weights(shape):
    op = create_operator('g', 'group_matmul', attrs={'BT': True, 'topk': 2, 'active_experts': 3})
    inputs = [shape, [8, 32, 16], [1, 3, 2]]
    outputs = op.infer_shapes(inputs)
    assert outputs == [[*shape[:-1], 32]]
    assert op.infer_flops(inputs) == 2 * 6 * 16 * 32
    other = (6 * 16 + 6 * 32) * 2 + 6 * 4
    for hits in (3, 0, 8):
        op.attrs['active_experts'] = hits
        assert op.infer_memory(inputs, ['bf16', 'bf16', 'int32'], outputs, ['bf16']) == other + hits * 16 * 32 * 2
    del op.attrs['active_experts']
    assert op.infer_memory(inputs, ['bf16', 'bf16', 'int32'], outputs, ['bf16']) == other + 8 * 16 * 32 * 2
    op.attrs['active_experts'] = 9
    with pytest.raises(ValueError, match='active_experts'):
        op.infer_memory(inputs, ['bf16', 'bf16', 'int32'], outputs, ['bf16'])


@pytest.mark.parametrize('scale,axis,scale_bytes', [([8, 2, 4], 0, 2.5 * 2 * 4 * 4),
                                                     ([1], None, 4), ([8, 2, 4], None, 8 * 2 * 4 * 4)])
def test_quant_weight_scale_is_independent_of_activation_scale(scale, axis, scale_bytes):
    op = create_operator('g', 'quant_group_matmul', attrs={
        'active_experts': 2.5, 'effective_pairs': 3.25, 'weight_scale_expert_axis': axis})
    shapes = [[4, 16], [4, 2], [8, 16, 32], scale, [1, 3, 2]]
    before = deepcopy(shapes)
    dtypes = ['fp8', 'fp32', 'fp8', 'fp32', 'int32']
    assert op.infer_flops(shapes) == 2 * 3.25 * 16 * 32
    total = op.infer_memory(shapes, dtypes, op.infer_shapes(shapes), ['bf16'])
    assert op.weight_read_bytes == 2.5 * 16 * 32 + scale_bytes
    assert total == op.weight_read_bytes + 4 * 16 + 4 * 2 * 4 + 6 * 4 + 4 * 32 * 2
    assert shapes == before


def test_local_topk_drives_generic_moe_without_scaling_dense_weights():
    meta = extract_model_meta(dict(model_type='llama', architectures=['LlamaForCausalLM'],
        num_hidden_layers=2, hidden_size=64, num_attention_heads=8, num_key_value_heads=8,
        head_dim=8, intermediate_size=128, vocab_size=100, max_position_embeddings=64,
        num_local_experts=8, num_experts_per_tok=2, moe_intermediate_size=32))
    fw = FrameworkConfig(tp_size=2)
    profile = meta.model_profile_cls(meta, fw)
    capacity = profile.local_weight_bytes('bf16', fw.parallel)
    # 两层，每专家每卡 3 × 64 × (32/2) 个 BF16 参数；一条 token 只命中两个。
    assert profile.active_weight_bytes('bf16', fw.parallel, 1) == capacity - 2 * 6 * 3 * 64 * 16 * 2
    graph = profile.graph
    for seq, hits in [(2, 3.5), (1, 2)]:
        assert not infer_shapes(graph, batch=1, seq=seq)
        ops = {op.op_type: op for op in graph.operators}
        assert 'dispatch' not in ops
        load = ops['moe_gateup'].expert_load
        assert load is ops['moe_down'].expert_load
        assert load.active_experts == pytest.approx(hits)
        assert load.effective_pairs == seq * 2
    assert profile.local_weight_bytes('bf16', fw.parallel) == capacity


def test_analytic_decode_bandwidth_uses_real_shared_pool_demand():
    meta = extract_model_meta(dict(model_type='base', architectures=['GenericForCausalLM'],
        num_hidden_layers=2, hidden_size=64, num_attention_heads=8, num_key_value_heads=8,
        head_dim=8, intermediate_size=128, vocab_size=100, max_position_embeddings=64,
        n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2, moe_intermediate_size=32))
    fw = FrameworkConfig(tp_size=2, dp_size=2, ep_size=4, batch=BatchConfig(num_requests=3))
    profile = BaseArchProfile(meta, fw)
    capacity = profile.local_weight_bytes('bf16', fw.parallel)
    # 3 个活跃请求，不是 ceil(3/2) * 2。共享专家必读，只有未命中的路由专家可扣除。
    misses = 8 * (1 - 2 / 8) ** 3
    expected = capacity - misses / 4 * 2 * 3 * 64 * 32 * 2
    assert profile.active_weight_bytes('bf16', fw.parallel, 3) == expected
    gpu = replace(get_gpu('h200'), mem_bw_gbps=0.001)
    result = compute_estimate(profile, SimConfig(framework=fw, infer=InferConfig(8, 4)), gpu)
    assert result.decode_step_time_s == pytest.approx(expected / 1e6)
    assert profile.local_weight_bytes('bf16', fw.parallel) == capacity


def test_shared_ep_json_excel_and_residency(tmp_path):
    worker = SIMWorker('examples/analyze_shared_ep.yaml', None, None, False)
    profile = worker.archprofile_obj
    par = worker.sc.framework.parallel
    capacity = profile.local_weight_bytes('fp8', par)
    phases = build_profile(worker)
    result = worker.run_analysis(phases)
    assert result.memory.weights_gb == pytest.approx(capacity / 1e9)
    assert capacity == 104_758_273_756
    hits = (256 * (1 - (1 - 8 / 256) ** 5) + 1) / 8
    per_expert = {'moe_gateup': 29_367_296, 'moe_down': 14_683_648}
    assert profile.active_weight_bytes('fp8', par, 5) == pytest.approx(
        capacity - (33 - hits) * sum(per_expert.values()) * 58)
    view = profile.graph.for_phase(prefill=False)
    assert not infer_shapes(view, batch=2, seq=1, pool_batch=5)
    ops = {op['op_type']: op for op in graph_to_dict(view)['operators']}
    for kind in ('dispatch', 'moe_gateup', 'moe_down', 'combine'):
        attrs = ops[kind]['attrs']
        assert attrs['pool_tokens'] == 5 and attrs['resident_experts'] == 33
        assert attrs['effective_pairs'] == 5.625 and attrs['allocated_pairs'] == 6
        assert attrs['active_experts'] == pytest.approx(hits)
    path = tmp_path / 'profile.xlsx'
    export_profile(worker, result, path, phases)
    book = load_workbook(path, read_only=True, data_only=True)
    rows = iter(book['算子明细'].values)
    headers = next(rows)
    records = [dict(zip(headers, row)) for row in rows]
    book.close()
    for kind, unit in per_expert.items():
        row = next(r for r in records if r.get('阶段') == 'Decode' and r['算子类型'] == kind)
        assert row['命中专家数'] == pytest.approx(hits)
        assert row['专家命中率 %'] == pytest.approx(hits / 33)
        assert row['专家权重读取字节'] == pytest.approx(hits * unit * 58)
        assert row['HBM 字节'] > row['专家权重读取字节']
        assert prod(ops[kind]['inputs'][2]['shape'][1:]) < unit  # FP8 权重还要加 FP32 Scale
