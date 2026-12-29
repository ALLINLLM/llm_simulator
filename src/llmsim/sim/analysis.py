"""分析与候选评估共享的模拟入口；不访问 Worker、报表或文件系统。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .compute import ComputeResult, compute_estimate
from .memory import MemoryBreakdown, compute_memory
from .timing import estimate_phases

if TYPE_CHECKING:
    from ..backends import GPUSpec
    from ..config import FrameworkConfig
    from ..model.metadata import ModelMeta
    from ..model.models.base import ArchProfile


@dataclass
class AnalysisResult:
    """一次完整分析的结果聚合：模型元数据、架构档案、GPU/框架配置与显存/计算估算。"""
    meta: "ModelMeta"
    archprofile_obj: "ArchProfile"
    gpu: "GPUSpec"
    fw: "FrameworkConfig"
    memory: "MemoryBreakdown"
    compute: "ComputeResult"
    warnings: list[str] = field(default_factory=list)


def estimate_compute(arch, sc, gpu, *, phases=None):
    """None 时自动计时；显式空列表保留无需逐算子计时的模型级近似。"""
    if phases is None:
        phases = estimate_phases(sc, gpu, arch.graph)
    return compute_estimate(arch, sc, gpu, phases=phases)


def analyze(arch, sc, gpu, *, phases=None) -> AnalysisResult:
    memory = compute_memory(arch, arch.meta, sc.framework, gpu, sc.calibration)
    compute = estimate_compute(arch, sc, gpu, phases=phases)
    warnings: list[str] = []
    if not memory.fits_single:
        warnings.append(f"memory {memory.total_gb:.1f}GB > card "
                        f"{memory.vram_per_card_gb:.1f}GB; "
                        f"need >= {memory.cards_needed} cards")
    return AnalysisResult(meta=arch.meta, archprofile_obj=arch, gpu=gpu, fw=sc.framework,
                          memory=memory, compute=compute, warnings=warnings)
