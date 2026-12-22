"""AMD Instinct：单卡稠密矩阵峰值，单位 TFLOPS。"""
from math import isfinite


def calculate_peak_tflops(
    num_wgp: int,
    simd_per_wgp: int,
    clock_ghz: float,
    mma_m: int,
    mma_n: int,
    mma_k: int,
    issue_cycles: int,
) -> float:
    """用每个 SIMD 的 Wave 级 WMMA 发射间隔计算峰值，不再乘 Wave 宽度。"""
    counts = (num_wgp, simd_per_wgp, mma_m, mma_n, mma_k, issue_cycles)
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("WGP, SIMD, WMMA dimensions and issue_cycles must be positive integers")
    if not isfinite(clock_ghz) or clock_ghz <= 0:
        raise ValueError("clock_ghz must be finite and positive")
    mac_per_simd_cycle = mma_m * mma_n * mma_k / issue_cycles
    return num_wgp * simd_per_wgp * mac_per_simd_cycle * 2 * clock_ghz / 1000


# https://rocm.blogs.amd.com/software-tools-optimization/mi450-asm-fp4-gemm-opt/README.html
# CDNA 5：发射间隔按公开峰值折算，非指令延迟。MI450X 与 MI455X 共享计算配置。
_mi450_fp8 = calculate_peak_tflops(256, 4, 2.4, 16, 16, 128, issue_cycles=8)
_mi450_fp4 = calculate_peak_tflops(256, 4, 2.4, 16, 16, 128, issue_cycles=4)

# 前代 CU/MFMA 不套用 WGP/WMMA 模型，使用 Instinct 产品表中的稠密规格。
# https://www.amd.com/en/products/specifications/accelerators.html
PROFILES = {
    "mi300x": {"tflops_bf16": 1307.4, "tflops_fp8_mult": 2.0},
    "mi355x": {"tflops_bf16": 2516.6, "tflops_fp8_mult": 2.0, "tflops_fp4": 10066.3},
    "mi450_series": {
        "tflops_bf16": 5000.0,
        "tflops_fp8_mult": _mi450_fp8 / 5000.0,
        "tflops_fp4": _mi450_fp4,
    },
}
