"""GPU/CPU 后端规格定义。

GPUSpec 描述单卡算力/带宽/显存，CpuOverheadSpec 描述调度器 CPU 开销；
具体数值由 backends/catalog.py 从内置或自定义 YAML 装载。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite


@dataclass
class GPUSpec:
    """单 GPU 后端规格。

    fp8/int8 峰值算力用 bf16 峰值 × 倍数表达，避免为每张卡重复维护各 dtype 峰值；
    YAML 中除已知字段外的自定义键收进 extra 透传（如厂商、互联拓扑备注）。
    """
    name: str
    tflops_bf16: float
    tflops_fp16: float = 0.0
    # fp8 峰值 = bf16 峰值 × tflops_fp8_mult（主流卡约 2×）
    tflops_fp8_mult: float = 2.0
    # int8/int4 峰值 = bf16 峰值 × tflops_int8_mult
    tflops_int8_mult: float = 2.0
    mem_bw_gbps: float = 0.0
    vram_per_card_gb: float = 0.0
    # 卡间互联带宽（NVLink/PCIe/HCCS 等），默认 900 GB/s（NVLink 级别）
    interconnect_bw_gbps: float = 900.0
    extra: dict = field(default_factory=dict)
    tflops_fp4: float | None = None  # 稠密 MXFP4/NVFP4，不等同于 INT4

    def effective_tflops(self, dtype: str) -> float:
        """返回单卡稠密峰值。没有 FP4 配置时拒绝把 BF16 或 INT4 当作 FP4。"""
        if dtype == "fp4":
            if self.tflops_fp4 is None:
                raise ValueError(f"{self.name} has no dense FP4 peak configured")
            return self.tflops_fp4
        if dtype == "fp16":
            return self.tflops_fp16 or self.tflops_bf16
        if dtype == "fp8":
            return self.tflops_bf16 * self.tflops_fp8_mult
        if dtype in ("int8", "int4"):
            return self.tflops_bf16 * self.tflops_int8_mult
        return self.tflops_bf16


@dataclass
class CpuOverheadSpec:
    """CPU 侧开销参数：每调度步固定成本与每 token CPU 处理成本，用于 GPU-bound/CPU-bound 判定。"""
    num_sched_cores: int
    # 每个调度步的固定 CPU 成本（微秒）
    sched_cost_us_per_step: float
    # 每 token 的 CPU 处理成本（微秒）
    us_per_token_cpu: float

    def __post_init__(self):
        if self.num_sched_cores < 1:
            raise ValueError('num_sched_cores 必须为正数')
        if not all(isfinite(v) and v >= 0 for v in (self.sched_cost_us_per_step, self.us_per_token_cpu)):
            raise ValueError('CPU 调度开销必须为非负有限值')

    def sched_step_seconds(self) -> float:
        return self.sched_cost_us_per_step / 1e6

    def per_token_cpu_seconds(self) -> float:
        return self.us_per_token_cpu / 1e6
