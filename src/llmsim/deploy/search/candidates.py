"""生成候选实例池与部署组合。只缓存同一权重布局和活跃批量的计时结果。"""
from dataclasses import replace
from itertools import product
from math import ceil, isfinite

from ...model.models.base import create_archprofile_obj
from ...model.structure import ParallelConfig
from ...sim.analysis import estimate_compute
from ...sim.memory import compute_memory
from .constraints import context_length, sizes, validated_layout
from .plans import Pool, build_plan


def iter_pools(worker, sc, opts, budget, rejects):
    """每个拓扑只建图一次，同一活跃批量复用计时；DP 按总并发向上取整分配。"""
    meta, gpu, calib = worker.meta, worker.gpu, sc.calibration
    fw, infer = sc.framework, sc.infer
    _, p_count = infer.resolve(fw, prefill=True)
    _, d_count = infer.resolve(fw, prefill=False)
    max_len = context_length(sc, meta)
    if max_len is None:
        rejects['context_length'] += 1
        return
    pp_choices = sizes(opts, 'pp_sizes', range(1, min(meta.num_hidden_layers, budget) + 1))
    pcp_choices = sizes(opts, 'pcp_sizes', [fw.parallel.pcp_size])
    dcp_choices = sizes(opts, 'dcp_sizes', [fw.parallel.dcp_size])
    tp_choices = sizes(opts, 'tp_sizes', range(1, budget + 1))
    shared_ep = fw.parallel.ep_dp_size > 1
    validate = worker.archprofile_obj.validate_parallel
    for tp, pp, pcp, dcp in product(tp_choices, pp_choices, pcp_choices, dcp_choices):
        cards = ParallelConfig.required_cards(fw.framework, tp, pp, pcp)
        if cards > budget:
            rejects['topology_budget'] += 1
            continue
        topology = dict(tp=tp, pp=pp, pcp=pcp, dcp=dcp, max_len=max_len)
        first = validated_layout(validate, meta, fw, rejects, **topology)
        if first is None:
            continue
        arch = None
        timings = {}
        # 共享专家即使只服务一条请求，也可能需要多个 DP 组才能容纳所有权重。
        limit = budget // cards if shared_ep else min(budget // cards, max(p_count, d_count))
        for n in range(1, limit + 1):
            # 共享池的专家分片取决于 DP，单副本放不下时仍要继续试更多副本。
            candidate_fw = first if n == 1 else validated_layout(validate, meta, fw, rejects, **topology, dp=n)
            if candidate_fw is None:
                continue
            ep = candidate_fw.ep_size
            if max(cards, ep) > 1 and sc.hardware.link_bandwidth(gpu) <= 0:
                rejects['no_interconnect'] += 1
                break
            candidate = replace(sc, framework=candidate_fw)
            if arch is None or shared_ep:
                arch = create_archprofile_obj(meta, candidate.framework, expand=False)
                memory = compute_memory(arch, meta, candidate.framework, gpu, calib)
                if not memory.fits_single:
                    rejects['memory'] += 1
                    if shared_ep:
                        continue
                    break
                timings.clear()
            p_local, d_local = ceil(p_count / n), ceil(d_count / n)
            key = min(p_local, fw.batch.max_num_seqs), min(d_local, fw.batch.max_num_seqs)
            if key not in timings:
                comp = estimate_compute(arch, candidate, gpu)
                timings[key] = comp.prefill_batch, comp.decode_batch, comp.ttft_s * 1000, comp.tpot_ms
            bp, bd, p_ms, d_ms = timings[key]
            if not all(isfinite(v) and v > 0 for v in (p_ms, d_ms)):
                raise ValueError('候选配置的阶段耗时无效')
            yield Pool(tp, pp, pcp, dcp, ep, candidate_fw.parallel.sp_size, n, cards * n, max_len, fw.batch.max_num_seqs,
                       memory.total_gb, bp, bd, ceil(p_local / bp), p_ms, d_ms,
                       min(p_count, n * bp) * 1000 / p_ms,
                       min(d_count, n * bd) * 1000 / (d_ms * infer.output_tokens))


def iter_plans(pools, sc, mode, budget, transfer_ms, rejects):
    """先产出合部署候选；PD 只保留可用池，不物化所有方案的笛卡尔积。"""
    fw, infer = sc.framework, sc.infer
    _, p_requests = infer.resolve(fw, prefill=True)
    _, d_requests = infer.resolve(fw, prefill=False)
    shared_ep = fw.parallel.ep_dp_size > 1
    producers, consumers = [], []
    for pool in pools:
        enough = pool.instances * pool.decode_batch >= d_requests
        if not enough:
            rejects['decode_capacity'] += 1
        if mode != 'disaggregated' and enough:
            yield build_plan(pool, None, infer.output_tokens, p_requests, 0)
        if mode != 'colocated' and pool.ranks < budget:
            if shared_ep or pool.instances <= p_requests:
                producers.append(pool)
            if enough and (shared_ep or pool.instances <= d_requests):
                consumers.append(pool)
    if mode != 'colocated' and not (producers and consumers):
        rejects['no_pd_pair'] += 1
    for producer, consumer in product(producers, consumers):
        if producer.ranks + consumer.ranks > budget:
            rejects['rank_budget'] += 1
            continue
        yield build_plan(producer, consumer, infer.output_tokens, p_requests, transfer_ms)
