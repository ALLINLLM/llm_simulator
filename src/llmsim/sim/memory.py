from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..backends import GPUSpec
from ..model.metadata import DTYPE_BYTES, ModelMeta
from ..util.io import load_yaml, pkg_config_path
from ..config.config import FrameworkConfig


def load_calibration(yaml_path=None) -> dict:
    if yaml_path:
        return load_yaml(yaml_path)
    return load_yaml(pkg_config_path("calibration.yaml"))


@dataclass
class MemoryBreakdown:
    weights_gb: float
    kv_cache_gb: float
    activation_gb: float
    overhead_gb: float
    traffic_gb: float = 0.0            # R19: 逐算子访存量（读入+权重+写出），带宽分析用
    total_gb: float = 0.0
    vram_per_card_gb: float = 0.0
    cards_needed: int = 1
    fits_single: bool = True
    per_card_detail: dict = field(default_factory=dict)


def compute_memory(archprofile_obj: "ArchProfile", meta: ModelMeta, fw: FrameworkConfig, gpu: GPUSpec,
                   calib: dict | None = None) -> MemoryBreakdown:
    calib = calib or load_calibration()
    dt = fw.quant
    dt_bytes = DTYPE_BYTES[dt]
    par = fw.parallel
    tp = par.tp_size
    pp = max(par.pp_size, 1)
    dp = max(par.dp_size, 1)
    cp = max(par.cp_size, 1)
    cp_mode = par.cp_mode
    ep = max(par.ep_size, 1)

    ws = archprofile_obj.weight_stats
    if ws is None:
        raise ValueError("weight_stats missing: Graph.__post_init__ must generate "
                         "weight stats (or BaseArchProfile must carry analytic stats)")
    if par.ep_enabled:
        expt, nonexpt = ws.expert_share(dt)
        weights_gb = (expt / ep + nonexpt / tp / pp) / 1e9
    else:
        weights_gb = ws.bytes_with_quant(dt) / tp / pp / 1e9

    max_model_len = fw.max_model_len or meta.max_position_embeddings
    beam = max(int(fw.sampling.beam_width), 1)
    kv_tokens = fw.batch.max_num_seqs * max_model_len * beam
    kv_bytes = archprofile_obj.kv_bytes_per_token(meta, dt, tp, pp=pp)  # dp = replica, unchanged
    kv_gb = kv_bytes * kv_tokens / 1e9
    if cp_mode == "dcp":
        kv_gb /= cp  # deep context parallel splits the KV cache
    # NOTE: PCP splits prefill query chunks, KV stays replicated (no division).

    frag_kv = float(calib.get("fragmentation", {}).get("kv_frag_ratio", 0.05))
    peak_tokens = fw.chunked_prefill.chunk_size_tokens if fw.chunked_prefill.enabled \
        else fw.batch.max_num_batched_tokens
    act_overhead = float(calib.get("fragmentation", {}).get("act_overhead_ratio", 0.15))
    # ÷tp: SP sequence sharding within the TP group
    act_gb = peak_tokens * meta.hidden_size * meta.num_hidden_layers * dt_bytes * act_overhead / pp / tp / 1e9

    overhead_gb = kv_gb * frag_kv
    traffic_gb = _memory_traffic_gb(archprofile_obj.graph, tp, peak_tokens)
    total_gb = weights_gb + kv_gb + act_gb + overhead_gb

    vram = gpu.vram_per_card_gb
    cards_needed = max(par.total_cards, math.ceil(total_gb / vram))
    return MemoryBreakdown(
        weights_gb=weights_gb, kv_cache_gb=kv_gb, activation_gb=act_gb,
        overhead_gb=overhead_gb, traffic_gb=traffic_gb,
        total_gb=total_gb,
        vram_per_card_gb=vram, cards_needed=cards_needed,
        fits_single=total_gb <= vram,
        per_card_detail={"kv_bytes_per_token": kv_bytes,
                         "max_model_len": max_model_len, "peak_tokens": peak_tokens,
                         "dtype_bytes": float(dt_bytes), "pp_size": pp,
                         "dp_size": dp, "cp_size": cp, "cp_mode": cp_mode, "ep_size": ep,
                         "beam_width": beam, "world_size": par.world_size,
                         "total_cards": par.total_cards},
    )


def _memory_traffic_gb(graph, tp: int, seq: int) -> float:
    """R19：graph 逐算子访存量（读入+权重+写出）折算 GB（每 request prefill 批次）。

    仅作带宽受限分析的记录项，不替换 activation 驻留估算；graph 构建失败时
    优雅回退为 0。
    """
    try:
        from ..graph.infershape import memory_traffic_graph
        return memory_traffic_graph(graph, batch=1, seq=max(int(seq), 1)) / 1e9
    except Exception:  # noqa: BLE001  构不了图就给 0，分析流程不因 traffic 失败
        return 0.0
