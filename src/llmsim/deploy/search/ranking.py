"""在满足 SLA 的方案中按各自目标单遍选优，不依赖模型构造或模拟计时。"""
from collections import Counter

from .constraints import SearchLimits
from .plans import Plan


def objectives(plan: Plan):
    # 同一 SLA 下优先减少卡数，再用吞吐打破平局。所有排序均确定可复现。
    return {'min_ranks': (plan.ranks, -plan.tps, plan.ttft_ms, plan.tpot_ms),
            'min_ttft': (plan.ttft_ms, plan.ranks, -plan.tps),
            'min_tpot': (plan.tpot_ms, plan.ranks, -plan.tps),
            'max_tps': (-plan.tps, plan.ranks, plan.ttft_ms, plan.tpot_ms),
            'max_tps_per_rank': (-plan.tps_per_rank, plan.ranks, plan.ttft_ms)}


def rank_plans(plans, mode, limits: SearchLimits, rejects):
    """目标完全相同时保留先生成的方案，保证输出可复现。"""
    feasible = Counter()
    best = {'overall': {}}
    for name in ('colocated', 'disaggregated'):
        if mode in ('both', name):
            best[name] = {}
    for plan in plans:
        reason = limits.rejection(plan)
        if reason:
            rejects[reason] += 1
            continue
        feasible[plan.mode] += 1
        for metric, key in objectives(plan).items():
            for group in (best[plan.mode], best['overall']):
                if metric not in group or key < group[metric][0]:
                    group[metric] = (key, plan)
    winners = {name: {metric: plan for metric, (_, plan) in group.items()} for name, group in best.items()}
    return feasible, winners
