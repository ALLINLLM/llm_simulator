"""实例池与部署方案：合部署、PD 分离的吞吐、延迟和瓶颈计算。"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd


@dataclass(frozen=True)
class Pool:
    """一个并行拓扑，instances 是 DP 数；共享专家池时，专家跨这些副本切分。"""
    tp: int
    pp: int
    pcp: int
    dcp: int
    ep: int
    sp: int
    instances: int
    ranks: int
    max_model_len: int
    max_num_seqs: int
    memory_gb_per_rank: float
    prefill_batch: int
    decode_batch: int
    prefill_waves: int
    prefill_ms: float
    tpot_ms: float
    prefill_rps: float
    decode_rps: float


@dataclass(frozen=True)
class Plan:
    mode: str
    ranks: int
    ttft_ms: float
    tpot_ms: float
    tps: float
    rps: float
    tps_per_rank: float
    prefill: Pool
    decode: Pool | None  # 合部署共用 prefill 池，不重复计卡
    kv_ms_per_request: float
    bottleneck: str
    # 以下为分离部署的诊断项。合部署没有两个独立的服务池，不能用 1:1 代替。
    pd_ratio: str | None = None
    target_p_per_d: float | None = None
    actual_p_per_d: float | None = None
    pd_rank_ratio: str | None = None
    target_p_ranks_per_d_rank: float | None = None
    pd_balance_ratio: float | None = None
    prefill_rps: float | None = None
    decode_rps: float | None = None
    kv_transfer_rps: float | None = None
    prefill_capacity_utilization: float | None = None
    decode_capacity_utilization: float | None = None
    kv_transfer_capacity_utilization: float | None = None


def _ratio(p: int, d: int) -> str:
    divisor = gcd(p, d)
    return f'{p // divisor}:{d // divisor}'


def build_plan(p, d, output, requests, transfer_ms):
    """在相同负载下比较稳态输出 TPS；TTFT 是本轮最后一批的保守完成时间。"""
    ttft = p.prefill_ms * p.prefill_waves
    if d is None:
        # 共用设备的两段工作按每请求消耗的服务时间相加。
        rps = 1 / (1 / p.prefill_rps + 1 / p.decode_rps)
        return Plan('colocated', p.ranks, ttft, p.tpot_ms, rps * output, rps,
                    rps * output / p.ranks, p, None, 0., 'shared')
    rp, rd, rk = p.prefill_rps, d.decode_rps, 1000 / transfer_ms
    rates = {'prefill': rp, 'decode': rd, 'kv_link': rk}
    limiting = min(rates, key=rates.get)
    rps = rates[limiting]
    ranks = p.ranks + d.ranks
    # 供需比只比较两个池的能力；实际可达的稳态流量还受共享 KV 链路限制。
    target = (rd / d.instances) / (rp / p.instances)
    return Plan(
        'disaggregated', ranks, ttft + requests * transfer_ms, d.tpot_ms,
        rps * output, rps, rps * output / ranks, p, d, transfer_ms, limiting,
        pd_ratio=_ratio(p.instances, d.instances), target_p_per_d=target,
        actual_p_per_d=p.instances / d.instances, pd_rank_ratio=_ratio(p.ranks, d.ranks),
        target_p_ranks_per_d_rank=target * (p.ranks / p.instances) / (d.ranks / d.instances),
        pd_balance_ratio=rp / rd, prefill_rps=rp, decode_rps=rd, kv_transfer_rps=rk,
        prefill_capacity_utilization=rps / rp, decode_capacity_utilization=rps / rd,
        kv_transfer_capacity_utilization=rps / rk,
    )
