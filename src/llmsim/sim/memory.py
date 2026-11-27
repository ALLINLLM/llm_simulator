from __future__ import annotations

import math
from dataclasses import dataclass

from ..backends import GPUSpec
from ..model.metadata import DTYPE_BYTES, ModelMeta
from ..util.io import load_yaml, pkg_config_path
from .config import FrameworkConfig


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
    total_gb: float
    vram_per_card_gb: float
    cards_needed: int
    fits_single: bool
    per_card_detail: dict


def _kv_bytes_per_token(meta: ModelMeta, dt: str, tp: int, pp: int = 1) -> float:
    nkv = meta.num_key_value_heads // tp
    return 2.0 * meta.num_hidden_layers * nkv * meta.head_dim * DTYPE_BYTES[dt] / max(pp, 1)


def compute_memory(meta: ModelMeta, fw: FrameworkConfig, gpu: GPUSpec,
                   calib: dict | None = None) -> MemoryBreakdown:
    calib = calib or load_calibration()
    dt = fw.quant
    dt_bytes = DTYPE_BYTES[dt]
    tp = fw.tp_size
    pp = max(fw.pp_size, 1)

    weights_gb = meta.n_params * dt_bytes / tp / pp / 1e9

    max_model_len = fw.max_model_len or meta.max_position_embeddings
    kv_tokens = fw.batch.max_num_seqs * max_model_len
    kv_gb = _kv_bytes_per_token(meta, dt, tp, pp=pp) * kv_tokens / 1e9

    frag_kv = float(calib.get("fragmentation", {}).get("kv_frag_ratio", 0.05))
    peak_tokens = fw.chunked_prefill.chunk_size_tokens if fw.chunked_prefill.enabled \
        else fw.batch.max_num_batched_tokens
    act_overhead = float(calib.get("fragmentation", {}).get("act_overhead_ratio", 0.15))
    act_gb = peak_tokens * meta.hidden_size * meta.num_hidden_layers * dt_bytes * act_overhead / pp / 1e9

    overhead_gb = kv_gb * frag_kv
    total_gb = weights_gb + kv_gb + act_gb + overhead_gb

    vram = gpu.vram_per_card_gb
    cards_needed = max(tp * pp, math.ceil(total_gb / vram))
    return MemoryBreakdown(
        weights_gb=weights_gb, kv_cache_gb=kv_gb, activation_gb=act_gb,
        overhead_gb=overhead_gb, total_gb=total_gb,
        vram_per_card_gb=vram, cards_needed=cards_needed,
        fits_single=total_gb <= vram,
        per_card_detail={"kv_bytes_per_token": _kv_bytes_per_token(meta, dt, tp, pp=pp),
                         "max_model_len": max_model_len, "peak_tokens": peak_tokens,
                         "dtype_bytes": float(dt_bytes), "pp_size": pp},
    )
