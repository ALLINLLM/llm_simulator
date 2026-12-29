"""搜索选项、拓扑过滤和服务约束。具体架构的合法性由 Model 判定。"""
from dataclasses import dataclass, replace
from math import isfinite

from ...config import PhaseInput
from ...model.structure import LayoutError, ParallelConfig
from .plans import Plan


@dataclass(frozen=True)
class SearchLimits:
    low: int
    high: int
    ttft: float
    tpot: float
    min_tps: float
    kv_bandwidth_gbps: float = 50
    kv_latency_us: float = 10

    def rejection(self, plan: Plan) -> str | None:
        """按固定优先级只统计首个拒绝原因；边界值本身可接受。"""
        if not self.low <= plan.ranks <= self.high:
            return 'rank_budget'
        if plan.ttft_ms > self.ttft:
            return 'ttft'
        if plan.tpot_ms > self.tpot:
            return 'tpot'
        if plan.tps < self.min_tps:
            return 'tps'
        return None

    def as_dict(self):
        return {'world_size': [self.low, self.high], 'max_ttft_ms': self.ttft, 'max_tpot_ms': self.tpot,
                'min_tps': self.min_tps, 'kv_bandwidth_gbps': self.kv_bandwidth_gbps,
                'kv_latency_us': self.kv_latency_us}


def _positive(name, value, *, zero=False):
    if type(value) not in (float, int) or not isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f'{name} 必须是有限的' + ('非负数' if zero else '正数'))
    return value


def sizes(options, key, default):
    values = options.get(key, default)
    if not values or not isinstance(values, (range, list, tuple)) or any(type(v) is not int or v < 1 for v in values):
        raise ValueError(f'{key} 须为非空正整数列表')
    return sorted(set(values))


def parse_options(sc, opts):
    """校验搜索选项，针对覆盖参数返回独立场景，不修改基线配置。"""
    known = {'max_ttft_ms', 'max_tpot_ms', 'max_ttft', 'max_tpot', 'min_tps', 'world_size',
             'prompt_tokens', 'mode', 'tp_sizes', 'pp_sizes', 'pcp_sizes', 'dcp_sizes',
             'kv_bandwidth_gbps', 'kv_latency_us'}
    if unknown := set(opts) - known:
        raise ValueError(f'未知 search 配置项: {sorted(unknown)}')
    mode = opts.get('mode', 'both')
    if mode not in ('both', 'colocated', 'disaggregated'):
        raise ValueError('mode 须为 both / colocated / disaggregated')
    bounds = opts.get('world_size', [1, 8])
    if type(bounds) is int:
        bounds = [1, bounds]
    if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
            or any(type(n) is not int for n in bounds) or not 1 <= bounds[0] <= bounds[1]):
        raise ValueError('world_size 须为正整数上限或 [最少卡数, 最多卡数]')
    low, high = bounds
    ttft = _positive('max_ttft_ms', opts.get('max_ttft_ms', opts.get('max_ttft')))
    tpot = _positive('max_tpot_ms', opts.get('max_tpot_ms', opts.get('max_tpot')))
    min_tps = _positive('min_tps', opts.get('min_tps', 0), zero=True)
    bw = _positive('kv_bandwidth_gbps', opts.get('kv_bandwidth_gbps', 50))
    latency = _positive('kv_latency_us', opts.get('kv_latency_us', 10), zero=True)
    if 'prompt_tokens' in opts:
        prompt = opts['prompt_tokens']
        if type(prompt) is not int or prompt < 1:
            raise ValueError('prompt_tokens 必须为正整数')
        sc = replace(sc, infer=replace(sc.infer, input_tokens=prompt,
                                      prefill=PhaseInput(prompt, sc.infer.prefill.num_requests)))
    if sc.infer.output_tokens < 1:
        raise ValueError('搜索需要正数 output_tokens')
    return sc, mode, SearchLimits(low, high, ttft, tpot, min_tps, bw, latency)


def context_length(sc, meta):
    fw, infer = sc.framework, sc.infer
    prompt, _ = infer.resolve(fw, prefill=True)
    context, _ = infer.resolve(fw, prefill=False)
    required = max(prompt + max(0, fw.sampling.reasoning_tokens), context + infer.output_tokens)
    required += max(0, fw.sampling.system_tokens)
    length = fw.max_model_len or required
    if required > length or (meta.max_position_embeddings and length > meta.max_position_embeddings):
        return None
    return length


def validated_layout(validate, meta, fw, rejects, **topology):
    """拓扑创建和模型检查共用同一条拒绝路径。"""
    try:
        layout = ParallelConfig.candidate(fw, **topology)
        validate(meta, layout.parallel)
        return layout
    except ValueError as exc:
        rejects[exc.reason if isinstance(exc, LayoutError) else 'parallel_constraints'] += 1
        return None
