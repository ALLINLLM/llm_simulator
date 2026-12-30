"""模型工作量：单步、各阶段和请求批次的原始统计。"""
from __future__ import annotations

from dataclasses import dataclass

from ..execution.context import ExecutionContext
from .graph import execution_stats


@dataclass(frozen=True)
class ModelWork:
    """原始工作量；local_wire 计两端，wire 与 pp_wire 按 PP 传输去重。"""
    flops: float
    attention_flops: float
    hbm: float = 0
    wire: float = 0
    cp_wire: float = 0
    pp_wire: float = 0
    local_wire: float = 0
    calls: int = 0

    @property
    def intensity(self):
        return self.flops / self.hbm if self.hbm else None

    @classmethod
    def aggregate(cls, operators):
        flops = attention = hbm = wire = cp = pp = local = 0.0
        calls = 0
        for op in operators:
            calls += op.calls
            flops += op.flops
            if op.attention_work:
                attention += op.flops
            hbm += op.hbm
            local += op.wire
            wire += op.accounted_wire
            if op.context_parallel:
                cp += op.accounted_wire
            if op.pipeline_role:
                pp += op.accounted_wire
        return cls(flops, attention, hbm, wire, cp, pp, local, calls)


def step_work(prof, fw, step):
    """使用实际调度批量、有效专家池和累计 KV；硬件校准不修改原始工作量。"""
    phase_model = getattr(prof, 'phase_models', {}).get(step.phase)
    if phase_model is not None and phase_model.graph is not None:
        return ModelWork.aggregate(execution_stats(phase_model, step, fw))
    if prof.graph is not None:
        return ModelWork.aggregate(execution_stats(prof.graph, step, fw))
    from ..layers.parallel.context import analytic_collectives
    from ..layers.parallel.pipeline import analytic_pipeline_bytes

    par = fw.parallel_for(prefill=step.prefill)
    linear, attention = prof.flop_components(
        step.width, None if step.prefill else step.global_kv, par.tp_size, par.ep_size,
        step.pool_batch / step.batch, visible_kv=step.global_kv)
    cp = sum(n * op.infer_traffic(inputs, types, op.infer_shapes(inputs), types)
             for op, inputs, types, n in analytic_collectives(prof.meta, par, step)) * step.repeats
    pp = analytic_pipeline_bytes(prof.meta, par, step) * step.repeats
    count = step.batch * step.repeats
    return ModelWork((linear + attention) * count, attention * count, wire=cp + pp,
                     cp_wire=cp, pp_wire=pp, local_wire=cp + 2 * pp)


def request_flops(prof, fw, steps, first_flops, requests):
    """最忙副本的所有 Prefill 请求。共享专家池尾批不能按满批槽位外推。"""
    par = fw.parallel_for(prefill=True)
    batch = steps[0].batch
    local = -(-requests // par.dp_size)
    if local == batch:
        return first_flops
    if par.ep_dp_size == 1 or requests % par.dp_size == 0:
        return first_flops * local / batch
    # 稠密部分按最忙副本、专家部分按全池实际请求数估计。
    return sum(step_work(prof, fw, ExecutionContext.create(
        par, prefill=True, batch=local, width=s.width, kv=s.global_kv,
        pool_batch=requests, repeats=s.repeats)).flops for s in steps)
