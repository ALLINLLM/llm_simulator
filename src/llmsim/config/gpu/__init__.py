"""可独立调用的单 GPU 理论峰值公式和按厂商划分的计算配置。"""
from math import isfinite

from . import amd, nvidia
from .amd import calculate_peak_tflops
from .nvidia import calculate_tensor_core_tflops

__all__ = ["calculate_peak_tflops", "calculate_tensor_core_tflops",
           "calculate_hbm_bandwidth_gbps", "resolve_peak_profile"]

_PROFILES = {"amd": amd.PROFILES, "nvidia": nvidia.PROFILES}


def resolve_peak_profile(cfg: dict) -> dict:
    """仅在 YAML 显式引用计算配置时补全峰值，保留手工覆盖值。"""
    if "peak_profile" not in cfg:
        return cfg
    vendor = str(cfg.get("vendor", "")).lower()
    profile = cfg["peak_profile"]
    if vendor not in _PROFILES or profile not in _PROFILES[vendor]:
        raise ValueError(f"unknown GPU peak profile: {vendor}/{profile}")
    result = {**_PROFILES[vendor][profile], **cfg}
    result.setdefault("tflops_fp16", result["tflops_bf16"])
    return result


def calculate_hbm_bandwidth_gbps(stacks: int, bits_per_stack: int, pin_gbps: float) -> float:
    """每引脚有效数据率用 Gb/s，返回十进制 GB/s，与 GPUSpec.mem_bw_gbps 一致。"""
    if any(type(n) is not int or n <= 0 for n in (stacks, bits_per_stack)):
        raise ValueError("stacks and bits_per_stack must be positive integers")
    if not isfinite(pin_gbps) or pin_gbps <= 0:
        raise ValueError("pin_gbps must be finite and positive")
    return stacks * bits_per_stack * pin_gbps / 8
