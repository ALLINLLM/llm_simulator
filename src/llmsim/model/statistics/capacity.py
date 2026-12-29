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
    par = fw.parallel
    pp = max(par.pp_size, 1)
    dp = max(par.dp_size, 1)
    archprofile_obj.validate_parallel(meta, par)
    ep = max(par.ep_size, 1)

    ws = archprofile_obj.weight_stats
    if ws is None:
        raise ValueError("weight_stats missing: Graph.__post_init__ must generate "
                         "weight stats (or BaseArchProfile must carry analytic stats)")
    # 图模型和解析模型各自计算 TP/EP 本地驻留量，容量只再按 PP 平摊。
    weights_gb = archprofile_obj.local_weight_bytes(dt, par) / pp / 1e9

    max_model_len = fw.max_model_len or meta.max_position_embeddings
    beam = max(int(fw.sampling.beam_width), 1)
    # 最坏情形：每条序列都长到 max_model_len，beam search 每请求多存 beam-1 条
    # PCP 不直接切 KV 容量；DCP 按序列分片，最满 rank 按向上取整计。
    kv_bytes = archprofile_obj.kv_bytes_per_token(meta, dt, par.attention_tp_size, pp=pp)
    kv_gb = kv_bytes * par.kv_rows(max_model_len) * fw.batch.max_num_seqs * beam / 1e9

    frag_kv = float(calib.get("fragmentation", {}).get("kv_frag_ratio", 0.05))
    peak_tokens = fw.batch.max_num_batched_tokens
    if fw.chunked_prefill.enabled:
        peak_tokens = min(peak_tokens, fw.chunked_prefill.chunk_size_tokens)
    act_overhead = float(calib.get("fragmentation", {}).get("act_overhead_ratio", 0.15))
    # 在容量预算的那一轮上实际建图。没有匹配到 SP 子图时，不按配置组宽打折。
    step = ExecutionContext.create(par, prefill=True, batch=1, width=peak_tokens)
    peak_tokens = step.seq
    graph = archprofile_obj.graph
    view = execution_graph(graph, step, par) if graph is not None else None
    traffic_gb = ModelWork.aggregate(operator_stats(view)).hbm / 1e9 if view is not None else 0.0
    share = float(calib.get('fragmentation', {}).get('sp_activation_fraction', 0.5))
    act_bytes, sp = activation_peak_bytes(meta, step, view, dtype_bytes=dt_bytes, pp=pp,
                                          overhead=act_overhead, sp_fraction=share)
    act_gb = act_bytes / 1e9

    overhead_gb = kv_gb * frag_kv
    total_gb = weights_gb + kv_gb + act_gb + overhead_gb

    return ModelCapacity(weights_gb, kv_gb, act_gb, overhead_gb, traffic_gb, total_gb,
        per_card_detail={"kv_bytes_per_token": kv_bytes,
                         "max_model_len": max_model_len, "peak_tokens": peak_tokens,
                         "dtype_bytes": float(dt_bytes), "pp_size": pp,
                         "dp_size": dp, "ep_size": ep, "ep_dp_size": par.ep_dp_size, "sp_size": sp,
                         "pcp_size": par.pcp_size, "dcp_size": par.dcp_size,
                         "kv_tokens_per_seq": par.kv_rows(max_model_len),
                         "beam_width": beam, "world_size": par.world_size,
                         "total_cards": par.total_cards},
    )
