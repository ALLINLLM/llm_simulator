"""消费模型的单卡容量估算，与设备显存比较，给出 fits_single 和部署卡数下界。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..backends import GPUSpec
from ..model.metadata import ModelMeta
from ..model.statistics import model_capacity
from .. import config
from ..config.config import FrameworkConfig


@dataclass
class MemoryBreakdown:
    """显存构成明细（GB），total 与逐项之和对应，另带单卡核查结论与元信息。"""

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
    """显存核算入口：权重 + KV + 激活 + 碎片 → 单卡 VRAM 与卡片数判定。

    并行切分语义：TP/PP 切权重与 KV；DP 是整机副本不摊薄；dcp 切 KV，
    pcp 只切 prefill 块（KV 仍复制）；激活按 chunk 窗口峰值计。
    """
    calib = calib or config.load_calibration()
    capacity = model_capacity(archprofile_obj, fw, calib)
    prefill_par = fw.parallel_for(prefill=True)
    decode_par = fw.parallel_for(prefill=False)
    vram = gpu.vram_per_card_gb
    stage_cards = max(
        prefill_par.total_cards * prefill_par.dp_size,
        decode_par.total_cards * decode_par.dp_size,
    )
    cards_needed = max(stage_cards, math.ceil(capacity.total_gb / vram))
    return MemoryBreakdown(**vars(capacity), vram_per_card_gb=vram, cards_needed=cards_needed,
                           fits_single=capacity.total_gb <= vram)
