"""NVIDIA：以 SM 和 Tensor Core 为单位计算单卡稠密矩阵峰值。"""
from math import isfinite


def calculate_tensor_core_tflops(
    num_sm: int,
    tensor_cores_per_sm: int,
    clock_ghz: float,
    mac_per_core_cycle: int,
) -> float:
    """mac_per_core_cycle 为一个 Tensor Core 每周期的标量等效乘加次数。"""
    counts = (num_sm, tensor_cores_per_sm, mac_per_core_cycle)
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("SM, Tensor Core and MAC counts must be positive integers")
    if not isfinite(clock_ghz) or clock_ghz <= 0:
        raise ValueError("clock_ghz must be finite and positive")
    return num_sm * tensor_cores_per_sm * mac_per_core_cycle * 2 * clock_ghz / 1000


# H100 SXM：132 个启用的 SM，按 1.83 GHz 估算，与规格表的稠密值接近。
# https://www.nvidia.com/en-us/data-center/h100/
# HGX B300 的 108 PFLOPS 为 8 卡稠密 FP4；Rubin 取 NVL72 稠密列，非稀疏推理列。
# https://www.nvidia.com/en-us/data-center/hgx/
# https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/
PROFILES = {
    "h100_sxm": {
        "tflops_bf16": calculate_tensor_core_tflops(132, 4, 1.83, mac_per_core_cycle=512),
        "tflops_fp8_mult": 2.0,
    },
    "hgx_b300": {"tflops_bf16": 2250.0, "tflops_fp8_mult": 2.0, "tflops_fp4": 108000 / 8},
    "rubin_nvl72": {
        "tflops_bf16": 288000 / 72,
        "tflops_fp8_mult": 1260 / 288,
        "tflops_fp4": 2520000 / 72,
    },
}
