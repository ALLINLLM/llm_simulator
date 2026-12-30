"""单卡权重、KV Cache、激活峰值及容量窗口的访存统计。"""
from dataclasses import dataclass

from ..metadata.dtypes import DTYPE_BYTES
from ..execution.context import ExecutionContext
from ..execution.inference import execution_graph
from .graph import operator_stats
from .work import ModelWork


def activation_peak_bytes(meta, step, view, *, dtype_bytes, pp, overhead, sp_fraction):
    """激活峰值策略入口。后续可用 view 中张量的生产/消费区间替换比例估算。"""
    if not 0 <= sp_fraction <= 1:
        raise ValueError('sp_activation_fraction must be in [0, 1]')
    layout = view.spec.sequence_layout if view is not None else None
    sp = layout.size if layout else 1
    base = step.batch * step.seq * meta.hidden_size * meta.num_hidden_layers * dtype_bytes * overhead / pp
    return base * (1 - sp_fraction + sp_fraction / sp), sp


@dataclass(frozen=True)
class ModelCapacity:
    weights_gb: float
    kv_cache_gb: float
    activation_gb: float
    overhead_gb: float
    traffic_gb: float
    total_gb: float
    per_card_detail: dict


def model_capacity(archprofile_obj, fw, calib):
    """单卡常驻容量和激活预算。容量不随当前专家命中率下降。"""
    meta = archprofile_obj.meta
    dt = fw.quant
    dt_bytes = DTYPE_BYTES[dt]
    prefill_par = fw.parallel_for(prefill=True)
    decode_par = fw.parallel_for(prefill=False)
    archprofile_obj.validate_parallel(meta, prefill_par)
    archprofile_obj.validate_parallel(meta, decode_par)
    prefill_pp = max(prefill_par.pp_size, 1)
    decode_pp = max(decode_par.pp_size, 1)

    ws = archprofile_obj.weight_stats
    if ws is None:
        raise ValueError("weight_stats missing: Graph.__post_init__ must generate "
                         "weight stats (or BaseArchProfile must carry analytic stats)")
    # Prefill/Decode 可有不同 TP/EP/PP；常驻权重按两个阶段的最重本地副本预算。
    weights_gb = max(
        archprofile_obj.local_weight_bytes(dt, prefill_par) / prefill_pp,
        archprofile_obj.local_weight_bytes(dt, decode_par) / decode_pp,
    ) / 1e9

    max_model_len = fw.max_model_len or meta.max_position_embeddings
    beam = max(int(fw.sampling.beam_width), 1)
    # 持久 KV 由 Decode 布局承载；PCP 不直接切 KV，DCP 按序列分片。
    kv_bytes = archprofile_obj.kv_bytes_per_token(
        meta, dt, decode_par.attention_tp_size, pp=decode_pp,
    )
    kv_gb = kv_bytes * decode_par.kv_rows(max_model_len) * fw.batch.max_num_seqs * beam / 1e9

    frag_kv = float(calib.get("fragmentation", {}).get("kv_frag_ratio", 0.05))
    peak_tokens = fw.batch.max_num_batched_tokens
    if fw.chunked_prefill.enabled:
        peak_tokens = min(peak_tokens, fw.chunked_prefill.chunk_size_tokens)
    act_overhead = float(calib.get("fragmentation", {}).get("act_overhead_ratio", 0.15))
    # 在容量预算的那一轮上实际建图。没有匹配到 SP 子图时，不按配置组宽打折。
    step = ExecutionContext.create(prefill_par, prefill=True, batch=1, width=peak_tokens)
    peak_tokens = step.seq
    phase_model = getattr(archprofile_obj, 'phase_models', {}).get('Prefill')
    graph = phase_model.graph if phase_model is not None else archprofile_obj.graph
    view = (phase_model.bind_step(step, prefill_par) if phase_model is not None
            else execution_graph(graph, step, prefill_par)) if graph is not None else None
    traffic_gb = ModelWork.aggregate(operator_stats(view)).hbm / 1e9 if view is not None else 0.0
    share = float(calib.get('fragmentation', {}).get('sp_activation_fraction', 0.5))
    act_bytes, sp = activation_peak_bytes(meta, step, view, dtype_bytes=dt_bytes, pp=prefill_pp,
                                          overhead=act_overhead, sp_fraction=share)
    act_gb = act_bytes / 1e9

    overhead_gb = kv_gb * frag_kv
    total_gb = weights_gb + kv_gb + act_gb + overhead_gb

    return ModelCapacity(weights_gb, kv_gb, act_gb, overhead_gb, traffic_gb, total_gb,
        per_card_detail={"kv_bytes_per_token": kv_bytes,
                         "max_model_len": max_model_len, "peak_tokens": peak_tokens,
                         "dtype_bytes": float(dt_bytes), "pp_size": prefill_pp,
                         "dp_size": decode_par.dp_size, "ep_size": decode_par.ep_size,
                         "ep_dp_size": decode_par.ep_dp_size, "sp_size": sp,
                         "pcp_size": prefill_par.pcp_size, "dcp_size": decode_par.dcp_size,
                         "kv_tokens_per_seq": decode_par.kv_rows(max_model_len),
                         "world_size": decode_par.world_size,
                         "total_cards": max(prefill_par.total_cards, decode_par.total_cards),
                         "deployment_cards": max(prefill_par.total_cards * prefill_par.dp_size,
                                                  decode_par.total_cards * decode_par.dp_size),
                         "prefill_parallel": vars(prefill_par),
                         "decode_parallel": vars(decode_par),
                         "beam_width": beam},
    )
