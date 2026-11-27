from __future__ import annotations

from dataclasses import dataclass, field

from ..backends import CpuOverheadSpec, GPUSpec
from ..model.metadata import ModelMeta
from ..util.io import dataclass_dict
from .compute import ComputeResult, compute_estimate
from .config import FrameworkConfig, InferConfig
from .memory import MemoryBreakdown, compute_memory, load_calibration


@dataclass
class AnalysisResult:
    meta: ModelMeta
    gpu: GPUSpec
    fw: FrameworkConfig
    memory: MemoryBreakdown
    compute: ComputeResult
    warnings: list[str] = field(default_factory=list)


def issue_levels(issues) -> dict[str, int]:
    out = {"error": 0, "warn": 0, "info": 0}
    for i in issues or []:
        out[i.level] = out.get(i.level, 0) + 1
    return out


def run_analysis(meta, fw, gpu, cpu, infer, calib=None, issues=None) -> AnalysisResult:
    calib = calib or load_calibration()
    memory = compute_memory(meta, fw, gpu, calib)
    compute = compute_estimate(meta, fw, gpu, cpu, infer, calib, mem=memory)
    warnings: list[str] = []
    if not memory.fits_single:
        warnings.append(f"memory {memory.total_gb:.1f}GB > card {memory.vram_per_card_gb:.1f}GB; "
                        f"need >= {memory.cards_needed} cards")
    return AnalysisResult(meta=meta, gpu=gpu, fw=fw, memory=memory,
                          compute=compute, warnings=warnings)


def analysis_to_dict(result: AnalysisResult) -> dict:
    return {
        "model": dataclass_dict(result.meta),
        "gpu": dataclass_dict(result.gpu),
        "framework": dataclass_dict(result.fw),
        "memory": dataclass_dict(result.memory),
        "compute": dataclass_dict(result.compute),
        "warnings": list(result.warnings),
    }
