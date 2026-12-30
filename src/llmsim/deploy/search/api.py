"""部署搜索的编排入口：解析场景、枚举候选、按目标选优并序列化。"""
from collections import Counter
from dataclasses import asdict

from .candidates import iter_plans, iter_pools
from .constraints import parse_options
from .ranking import rank_plans


def search_deployments(worker, overrides=None):
    """返回各模式与全局的最优可行方案，以及约束和筛除计数。"""
    opts = {**(worker.cfg.get('search') or {}), **(overrides or {})}
    sc, mode, limits = parse_options(worker.sc, opts)
    fw, infer = sc.framework, sc.infer
    prompt, p_requests = infer.resolve(fw, prefill=True)
    context, d_requests = infer.resolve(fw, prefill=False)
    # 全模型的逻辑 KV 传一次，不乘 TP/PP 副本和重复 KV 头。链路为共享的有效带宽。
    prefix = prompt + max(0, fw.sampling.system_tokens) + max(0, fw.sampling.reasoning_tokens)
    kv_bytes = worker.archprofile_obj.request_kv_bytes(fw.quant, prefix)
    transfer_ms = kv_bytes / (limits.kv_bandwidth_gbps * 1e6) + limits.kv_latency_us / 1000
    if mode != 'colocated' and transfer_ms <= 0:
        raise ValueError('无法估算 PD 的 KV 传输时间')

    rejects = Counter()
    pools = iter_pools(worker, sc, opts, limits.high, rejects)
    plans = iter_plans(pools, sc, mode, limits.high, transfer_ms, rejects)
    feasible, best = rank_plans(plans, mode, limits, rejects)
    return {
        'status': 'ok' if feasible else 'infeasible',
        'search_space': {'mode': mode, 'tp_sizes': opts.get('tp_sizes', 'all_valid'),
                         'pp_sizes': opts.get('pp_sizes', 'all_valid'),
                         'pcp_sizes': opts.get('pcp_sizes', [fw.parallel.pcp_size]),
                         'dcp_sizes': opts.get('dcp_sizes', [fw.parallel.dcp_size]),
                         'enable_sp': fw.enable_sp, 'enable_ep': fw.ep_size > 1,
                         'shared_ep': fw.parallel.ep_dp_size > 1,
                         'chunked_prefill': asdict(fw.chunked_prefill),
                         'max_num_batched_tokens': fw.batch.max_num_batched_tokens},
        'timing_model': 'operator_graph' if any(
            model.graph is not None for model in worker.archprofile_obj.phase_models.values()
        ) else 'analytic',
        'workload': {'model': worker.cfg['model'], 'backend': sc.hardware.backend, 'framework': fw.framework,
                     'quant': fw.quant, 'prompt_tokens': prompt, 'decode_input_tokens': context,
                     'output_tokens': infer.output_tokens, 'prefill_requests': p_requests,
                     'decode_requests': d_requests, 'kv_bytes_per_request': kv_bytes},
        'limits': limits.as_dict(),
        'feasible': dict(feasible), 'rejections': dict(rejects),
        'recommendations': {name: {metric: asdict(plan) for metric, plan in group.items()}
                            for name, group in best.items()},
    }
