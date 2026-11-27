from __future__ import annotations

from dataclasses import dataclass, field

from ..backends import CpuOverheadSpec

VALID_FRAMEWORKS = ("vllm", "sglang")
VALID_QUANTS = ("bf16", "fp16", "fp8", "int8", "int4")


@dataclass
class BatchConfig:
    num_requests: int = 100
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 8192
    scheduling: str = "fcfs"


@dataclass
class ChunkedPrefillConfig:
    enabled: bool = True
    chunk_size_tokens: int = 2048


@dataclass
class SpecDecodeConfig:
    enabled: bool = False
    num_spec_tokens: int = 3
    draft_hit_rate: float = 0.8


@dataclass
class PrefixCachingConfig:
    enabled: bool = True
    prefix_hit_ratio: float = 0.0


@dataclass
class FrameworkConfig:
    framework: str = "vllm"
    batch: BatchConfig = field(default_factory=BatchConfig)
    chunked_prefill: ChunkedPrefillConfig = field(default_factory=ChunkedPrefillConfig)
    tp_size: int = 1
    pp_size: int = 1
    spec_decode: SpecDecodeConfig = field(default_factory=SpecDecodeConfig)
    prefix_caching: PrefixCachingConfig = field(default_factory=PrefixCachingConfig)
    quant: str = "bf16"
    max_model_len: int | None = None

    def __post_init__(self):
        if self.framework not in VALID_FRAMEWORKS:
            raise ValueError(f"framework must be one of {VALID_FRAMEWORKS}, got {self.framework}")
        if self.quant not in VALID_QUANTS:
            raise ValueError(f"quant must be one of {VALID_QUANTS}, got {self.quant}")


@dataclass
class InferConfig:
    input_tokens: int = 512
    output_tokens: int = 256


@dataclass
class SimConfig:
    backend_name: str = "h200"
    cpu: CpuOverheadSpec = field(default_factory=CpuOverheadSpec)
    framework: FrameworkConfig = field(default_factory=FrameworkConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    gpu_yaml: str | None = None
    calib_yaml: str | None = None


def _batch_from_dict(d) -> BatchConfig:
    d = d or {}
    return BatchConfig(
        num_requests=int(d.get("num_requests", 100)),
        max_num_seqs=int(d.get("max_num_seqs", 64)),
        max_num_batched_tokens=int(d.get("max_num_batched_tokens", 8192)),
        scheduling=str(d.get("scheduling", "fcfs")),
    )


def _chunk_from_dict(d) -> ChunkedPrefillConfig:
    d = d or {}
    return ChunkedPrefillConfig(
        enabled=bool(d.get("enabled", True)),
        chunk_size_tokens=int(d.get("chunk_size_tokens", 2048)),
    )


def _spec_from_dict(d) -> SpecDecodeConfig:
    d = d or {}
    return SpecDecodeConfig(
        enabled=bool(d.get("enabled", False)),
        num_spec_tokens=int(d.get("num_spec_tokens", 3)),
        draft_hit_rate=float(d.get("draft_hit_rate", 0.8)),
    )


def _prefix_from_dict(d) -> PrefixCachingConfig:
    d = d or {}
    return PrefixCachingConfig(
        enabled=bool(d.get("enabled", True)),
        prefix_hit_ratio=float(d.get("prefix_hit_ratio", 0.0)),
    )


def framework_from_dict(d: dict) -> FrameworkConfig:
    d = d or {}
    return FrameworkConfig(
        framework=str(d.get("name", "vllm")),
        batch=_batch_from_dict(d.get("batch")),
        chunked_prefill=_chunk_from_dict(d.get("chunked_prefill")),
        tp_size=int(d.get("tp_size", 1)),
        pp_size=int(d.get("pp_size", 1)),
        spec_decode=_spec_from_dict(d.get("spec_decode")),
        prefix_caching=_prefix_from_dict(d.get("prefix_caching")),
        quant=str(d.get("quant", "bf16")),
        max_model_len=d.get("max_model_len"),
    )


def sim_config_from_dict(d: dict) -> SimConfig:
    d = d or {}
    cpu_d = d.get("cpu") or {}
    cpu = CpuOverheadSpec(
        num_sched_cores=int(cpu_d.get("num_sched_cores", 8)),
        sched_cost_us_per_step=float(cpu_d.get("sched_cost_us_per_step", 50.0)),
        us_per_token_cpu=float(cpu_d.get("us_per_token_cpu", 1.0)),
    )
    infer_d = d.get("infer") or {}
    infer = InferConfig(
        input_tokens=int(infer_d.get("input_tokens", 512)),
        output_tokens=int(infer_d.get("output_tokens", 256)),
    )
    return SimConfig(
        backend_name=str(d.get("backend", "h200")),
        cpu=cpu,
        framework=framework_from_dict(d.get("framework")),
        infer=infer,
        gpu_yaml=d.get("gpu_yaml"),
        calib_yaml=d.get("calib_yaml"),
    )
