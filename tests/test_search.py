"""在小预算内穷举核对硬约束、PD 配比与吞吐目标。"""
import json
from dataclasses import replace
from itertools import product

import pytest

from llmsim.cli.main import main
from llmsim.config import PhaseInput
from llmsim.deploy.search import Pool, build_plan, search_deployments
from llmsim.worker.worker import SIMWorker


@pytest.fixture
def worker():
    return SIMWorker('examples/search.yaml', None, None, False)


def test_ranking_and_pd_conservation(worker):
    result = search_deployments(worker)
    assert result['status'] == 'ok'
    workload = result['workload']
    assert workload['kv_bytes_per_request'] == 4096 * 28 * 2 * 4 * 128 * 2
    best = result['recommendations']
    for mode, group in best.items():
        assert set(group) == {'min_ranks', 'min_ttft', 'min_tpot', 'max_tps', 'max_tps_per_rank'}
        for plan in group.values():
            p, d = plan['prefill'], plan['decode']
            assert plan['ranks'] == p['ranks'] + (d['ranks'] if d else 0)
            assert 1 <= plan['ranks'] <= 8
            assert plan['ttft_ms'] <= 800 and plan['tpot_ms'] <= 20
            assert plan['tps'] == pytest.approx(plan['rps'] * 256)
            assert plan['tps_per_rank'] == pytest.approx(plan['tps'] / plan['ranks'])
            assert plan['ranks'] >= group['min_ranks']['ranks']
            assert plan['tps'] <= group['max_tps']['tps']
            for pool in (p, d) if d else (p,):
                assert pool['memory_gb_per_rank'] <= worker.gpu.vram_per_card_gb
                assert pool['ranks'] == pool['tp'] * pool['pp'] * pool['pcp'] * pool['instances']
            if d:
                xfer = workload['kv_bytes_per_request'] / 50e6 + 0.01
                assert plan['kv_ms_per_request'] == pytest.approx(xfer)
                assert plan['ttft_ms'] == pytest.approx(p['prefill_ms'] * p['prefill_waves'] + 8 * xfer)
                assert plan['rps'] == pytest.approx(min(p['prefill_rps'], d['decode_rps'], 1000 / xfer))
                a, b = map(int, plan['pd_ratio'].split(':'))
                assert a * d['instances'] == b * p['instances']
                assert plan['target_p_per_d'] == pytest.approx(d['decode_rps'] * p['instances'] /
                                                               (p['prefill_rps'] * d['instances']))
                assert plan['actual_p_per_d'] == pytest.approx(p['instances'] / d['instances'])
                assert plan['pd_balance_ratio'] == pytest.approx(plan['actual_p_per_d'] / plan['target_p_per_d'])
                for stage, capacity in [('prefill', p['prefill_rps']), ('decode', d['decode_rps']),
                                        ('kv_transfer', 1000 / xfer)]:
                    assert plan[f'{stage}_rps'] == pytest.approx(capacity)
                    utilization = plan[f'{stage}_capacity_utilization']
                    assert 0 < utilization <= 1
                    assert utilization * capacity == pytest.approx(plan['rps'])
            else:
                for field in ('pd_ratio', 'actual_p_per_d', 'target_p_per_d', 'pd_balance_ratio',
                              'pd_rank_ratio', 'target_p_ranks_per_d_rank', 'prefill_rps', 'decode_rps',
                              'kv_transfer_rps', 'prefill_capacity_utilization', 'decode_capacity_utilization',
                              'kv_transfer_capacity_utilization'):
                    assert plan[field] is None
                assert plan['kv_ms_per_request'] == 0
                assert plan['rps'] == pytest.approx(1 / (1 / p['prefill_rps'] + 1 / p['decode_rps']))
    assert best['overall']['max_tps']['tps'] == max(best[m]['max_tps']['tps'] for m in ('colocated','disaggregated'))


@pytest.mark.parametrize('rp,rd,rk,balance,util', [
    (50, 100, 200, 0.5, (1, 0.5, 0.25)),   # P 供给不足
    (100, 50, 200, 2, (0.5, 1, 0.25)),    # D 处理能力不足
    (100, 100, 200, 1, (1, 1, 0.5)),      # 两池平衡
    (100, 100, 25, 1, (0.25, 0.25, 1)),   # 两池平衡但受限于 KV
    (100, 50, 25, 2, (0.25, 0.5, 1)),     # 供需比大于 1 不一定是 D 瓶颈
])
def test_pd_balance_and_rank_ratio(rp, rd, rk, balance, util):
    p = Pool(tp=4, pp=1, pcp=1, dcp=1, ep=1, sp=1, instances=2, ranks=8,
             max_model_len=2048, max_num_seqs=64, memory_gb_per_rank=10,
             prefill_batch=1, decode_batch=1, prefill_waves=1, prefill_ms=2000 / rp,
             tpot_ms=1, prefill_rps=rp, decode_rps=1)
    d = replace(p, tp=2, instances=4, prefill_rps=1, decode_rps=rd, tpot_ms=4000 / (rd * 10))
    plan = build_plan(p, d, output=10, requests=2, transfer_ms=1000 / rk)
    assert plan.pd_ratio == '1:2' and plan.actual_p_per_d == 0.5
    assert plan.pd_rank_ratio == '1:1'
    assert plan.target_p_per_d == pytest.approx(0.5 / balance)
    assert plan.target_p_ranks_per_d_rank == pytest.approx(1 / balance)
    assert plan.pd_balance_ratio == balance
    assert (plan.prefill_capacity_utilization, plan.decode_capacity_utilization,
            plan.kv_transfer_capacity_utilization) == pytest.approx(util)
    if rk < min(rp, rd):
        assert plan.bottleneck == 'kv_link'


def test_optimal_ratio_exhaustive_small_budget(worker):
    opts = dict(mode='disaggregated', tp_sizes=[1], pp_sizes=[1], world_size=[2, 5], max_ttft_ms=5000)
    result = search_deployments(worker, opts)
    assert result['feasible']['disaggregated'] == 10
    # 用独立的单池调用获取不同并发下的能力，手算全部整数实例配比的最大值。
    pools = {}
    for n in range(1, 5):
        one = search_deployments(worker, dict(opts, mode='colocated', world_size=[n, n]))
        pools[n] = one['recommendations']['overall']['min_ranks']['prefill']
    plan = result['recommendations']['disaggregated']['max_tps']
    link = 1000 / plan['kv_ms_per_request']
    expect = max(min(pools[p]['prefill_rps'], pools[d]['decode_rps'], link)
                 for p, d in product(pools, repeat=2) if p + d <= 5)
    assert plan['rps'] == pytest.approx(expect)
    slow = search_deployments(worker, dict(opts, kv_bandwidth_gbps=0.1, max_ttft_ms=1e6))
    assert slow['recommendations']['overall']['max_tps']['bottleneck'] == 'kv_link'


def test_filter_budget_memory_context_and_service(worker):
    opts = dict(tp_sizes=[1], pp_sizes=[1], world_size=[1, 2])
    for limits in [dict(max_ttft_ms=.001), dict(max_tpot_ms=.001), dict(min_tps=1e12),
                   dict(prompt_tokens=9000), dict(mode='disaggregated', world_size=[1, 1])]:
        result = search_deployments(worker, {**opts, **limits})
        assert result['status'] == 'infeasible' and not result['recommendations']['overall']
    worker.sc.infer.decode = PhaseInput(2048, 130)
    assert search_deployments(worker, opts)['rejections']['decode_capacity'] == 2
    worker.gpu = replace(worker.gpu, vram_per_card_gb=1)
    assert search_deployments(worker, opts)['rejections']['memory'] == 1


def test_sglang_pcp_checks_projection_group_not_physical_tp(worker):
    worker.sc.framework.framework = 'sglang'
    opts = dict(tp_sizes=[8], pcp_sizes=[2], pp_sizes=[1], mode='colocated')
    # 实际 Qwen2 使用普通 TP，不允许搜索返回假定 attn_tp 的 PCP 方案。
    result = search_deployments(worker, opts)
    assert result['status'] == 'infeasible' and result['rejections']['parallel_constraints'] == 1
    # 通用算法模板：28 个 Q 头可按 Attention TP4 切分，无需被物理 TP8 整除。
    worker.meta = replace(worker.meta, model_type='generic', architecture='GenericForCausalLM')
    result = search_deployments(worker, opts)
    assert result['status'] == 'ok'
    plan = result['recommendations']['colocated']['min_ranks']
    assert plan['ranks'] == 8 and plan['prefill']['pcp'] == 2


def test_overrides_do_not_mutate_config(worker):
    result = search_deployments(worker, dict(prompt_tokens=1024, world_size=[2, 2], mode='colocated',
                                             tp_sizes=[2, 3], pp_sizes=[1], dcp_sizes=[1, 2]))
    assert result['workload']['prompt_tokens'] == 1024
    assert result['workload']['decode_input_tokens'] == 4096
    assert result['rejections']['parallel_constraints'] == 1
    assert worker.sc.infer.prefill.input_tokens == 4096 and worker.sc.framework.pp_size == 2
    assert result['recommendations']['colocated']['min_ranks']['ranks'] == 2


@pytest.mark.parametrize('bad', [dict(world_size=[3, 1]), dict(kv_bandwidth_gbps=0),
                                 dict(max_tpot_ms=float('nan')), dict(tp_sizes=[]), dict(prompt_tokens=0)])
def test_invalid_options(worker, bad):
    with pytest.raises(ValueError):
        search_deployments(worker, bad)


def test_cli_pd_diagnostics(tmp_path, capsys):
    assert main(['search', '-c', 'examples/search.yaml', '--mode', 'disaggregated',
                 '-o', str(tmp_path)]) == 0
    text = capsys.readouterr().out
    plan = json.loads((tmp_path / 'search.json').read_text())['recommendations']['disaggregated']['max_tps']
    assert f"PD 供需比={plan['pd_balance_ratio']:.4f}" in text
    assert f"瓶颈={plan['bottleneck']}" in text
    assert f"{plan['decode_capacity_utilization']:.2%}" in text


def test_cli_search(tmp_path):
    args = ['search', '-c', 'examples/search.yaml', '-o', str(tmp_path), '--ranks', '1', '2',
            '--max-ttft', '2000', '--max-tpot', '50', '--prompt-tokens', '128']
    assert main(args) == 0
    result = json.loads((tmp_path / 'search.json').read_text())
    assert result['recommendations']['overall']['min_ranks']['ranks'] == 1
    assert main([*args, '--min-tps', '1e15']) == 1
    assert json.loads((tmp_path / 'search.json').read_text())['status'] == 'infeasible'


@pytest.mark.parametrize('requests', [1, 32])
def test_search_rebuilds_shared_expert_weights_for_each_dp(requests):
    w = SIMWorker('examples/analyze_shared_ep.yaml', None, None, False)
    w.sc.infer.prefill = w.sc.infer.decode = PhaseInput(128, requests)
    result = search_deployments(w)
    assert result['status'] == 'ok' and result['search_space']['shared_ep']
    pool = result['recommendations']['overall']['min_ranks']['prefill']
    assert (pool['tp'], pool['instances'], pool['ep'], pool['ranks']) == (2, 4, 8, 8)
    assert result['rejections']['memory'] == 2  # EP2、EP4 放不下，不应跳过 EP8


def test_search_limits_and_ranking_are_independent_of_simulation():
    from collections import Counter
    from llmsim.deploy.search.constraints import SearchLimits
    from llmsim.deploy.search.ranking import rank_plans

    limits = SearchLimits(low=2, high=4, ttft=100, tpot=10, min_tps=50)
    pool = Pool(2, 1, 1, 1, 1, 1, 1, 2, 128, 8, 1., 4, 4, 1, 100., 10., 10., 10.)
    base = build_plan(pool, None, output=10, requests=4, transfer_ms=0)
    assert base.tps == 50 and limits.rejection(base) is None
    rejected = [replace(base, ranks=1, ttft_ms=200), replace(base, ttft_ms=101, tpot_ms=20),
                replace(base, tpot_ms=11, tps=1), replace(base, tps=49)]
    assert [limits.rejection(plan) for plan in rejected] == ['rank_budget', 'ttft', 'tpot', 'tps']
    faster = replace(base, tps=60, tps_per_rank=30)
    tie = replace(faster, bottleneck='other')
    rejects = Counter()
    feasible, best = rank_plans(iter([base, *rejected, faster, tie]), 'colocated', limits, rejects)
    assert feasible == {'colocated': 3}
    assert rejects == {'rank_budget': 1, 'ttft': 1, 'tpot': 1, 'tps': 1}
    assert best['overall']['min_ranks'] is faster
    assert best['colocated']['max_tps'] is faster
