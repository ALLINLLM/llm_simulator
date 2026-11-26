from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GPUSpec:
    name: str
    tflops_bf16: float
    tflops_fp16: float
    tflops_fp8_mult: float = 2.0
    tflops_int8_mult: float = 2.0
    mem_bw_gbps: float = 0.0
    vram_per_card_gb: float = 0.0
    interconnect_bw_gbps: float = 900.0
    extra: dict = field(default_factory=dict)

    def effective_tflops(self, dtype: str) -> float:
        if dtype in ("bf16", "fp16"):
            return self.tflops_bf16
        if dtype == "fp8":
            return self.tflops_bf16 * self.tflops_fp8_mult
        if dtype in ("int8", "int4"):
            return self.tflops_bf16 * self.tflops_int8_mult
        return self.tflops_bf16


@dataclass
class CpuOverheadSpec:
    num_sched_cores: int = 8
    sched_cost_us_per_step: float = 50.0
    us_per_token_cpu: float = 1.0

    def sched_step_seconds(self) -> float:
        return self.sched_cost_us_per_step / 1e6

    def per_token_cpu_seconds(self) -> float:
        return self.us_per_token_cpu / 1e6
