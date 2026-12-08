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
class ParallelConfig:
    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    cp_size: int = 1
    cp_mode: str = "none"   # none | dcp | pcp
    ep_size: int = 1        # MoE expert parallelism; >1 must equal world_size

    def __post_init__(self):
        if self.cp_mode not in ("none", "dcp", "pcp"):
            raise ValueError(f"cp_mode must be one of none/dcp/pcp, got {self.cp_mode}")
        for n in ("tp_size", "pp_size", "dp_size", "cp_size", "ep_size"):
            if int(getattr(self, n)) < 1:
                raise ValueError(f"{n} must be >= 1")
        if self.ep_size > 1 and self.ep_size != self.world_size:
            raise ValueError(
                f"EP must span the whole model-parallel world: ep_size={self.ep_size} "
                f"!= world_size={self.world_size}")

    @property
    def sp_size(self) -> int:
        # vLLM: sequence parallelism is fused into tensor parallelism (sp == tp).
        return self.tp_size

    @property
    def world_size(self) -> int:
        return self.tp_size * self.pp_size * self.cp_size

    @property
    def total_cards(self) -> int:
        return self.world_size * self.dp_size   # dp replicates the whole model

    @property
    def ep_enabled(self) -> bool:
        return self.ep_size > 1


@dataclass
class HardwareConfig:
    interconnect_bw_gbps: float = 0.0   # 0 -> fall back to gpu spec
    topology: str = "single"            # single | nvlink | ib | multi-node

    def __post_init__(self):
        if self.topology not in ("single", "nvlink", "ib", "multi-node"):
            raise ValueError(f"unknown topology '{self.topology}'")


@dataclass
class SamplingConfig:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    beam_width: int = 1
    system_tokens: int = 0
    reasoning_tokens: int = 0
    max_new_tokens: int = 256
    early_stop: bool = True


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
    dp_size: int = 1
    cp_size: int = 1
    cp_mode: str = "none"
    ep_size: int = 1
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    spec_decode: SpecDecodeConfig = field(default_factory=SpecDecodeConfig)
    prefix_caching: PrefixCachingConfig = field(default_factory=PrefixCachingConfig)
    quant: str = "bf16"
    quant_explicit: bool = False
    max_model_len: int | None = None

    @property
    def parallel(self) -> ParallelConfig:
        return ParallelConfig(tp_size=self.tp_size, pp_size=self.pp_size,
                              dp_size=self.dp_size, cp_size=self.cp_size,
                              cp_mode=self.cp_mode, ep_size=self.ep_size)

    def __post_init__(self):
        if self.framework not in VALID_FRAMEWORKS:
            raise ValueError(f"framework must be one of {VALID_FRAMEWORKS}, got {self.framework}")
        if self.quant not in VALID_QUANTS:
            raise ValueError(f"quant must be one of {VALID_QUANTS}, got {self.quant}")
        self.parallel  # trigger validation on derived object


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
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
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


def _sampling_from_dict(d) -> SamplingConfig:
    d = d or {}
    return SamplingConfig(
        temperature=float(d.get("temperature", 1.0)),
        top_p=float(d.get("top_p", 1.0)),
        top_k=int(d.get("top_k", -1)),
        beam_width=int(d.get("beam_width", 1)),
        system_tokens=int(d.get("system_tokens", 0)),
        reasoning_tokens=int(d.get("reasoning_tokens", 0)),
        max_new_tokens=int(d.get("max_new_tokens", 256)),
        early_stop=bool(d.get("early_stop", True)),
    )


def _parallel_from_dict(d) -> dict:
    d = d or {}
    return {"tp": int(d.get("tp_size", 1)), "pp": int(d.get("pp_size", 1)),
            "dp": int(d.get("dp_size", 1)), "cp": int(d.get("cp_size", 1)),
            "ep": int(d.get("ep_size", 1)), "mode": str(d.get("cp_mode", "none"))}


def framework_from_dict(d: dict) -> FrameworkConfig:
    d = d or {}
    _p = d.get("parallel")
    _tp = int(d.get("tp_size", 1)) if "tp_size" in (d or {}) else (
        int((_p or {}).get("tp_size", 1)) if _p else 1)
    _pp = int(d.get("pp_size", 1)) if "pp_size" in (d or {}) else (
        int((_p or {}).get("pp_size", 1)) if _p else 1)
    return FrameworkConfig(
        framework=str(d.get("name", "vllm")),
        batch=_batch_from_dict(d.get("batch")),
        chunked_prefill=_chunk_from_dict(d.get("chunked_prefill")),
        tp_size=_tp, pp_size=_pp,
        dp_size=int(d.get("dp_size", (_p or {}).get("dp_size", 1))),
        cp_size=int(d.get("cp_size", (_p or {}).get("cp_size", 1))),
        cp_mode=str(d.get("cp_mode", (_p or {}).get("cp_mode", "none"))),
        ep_size=int(d.get("ep_size", (_p or {}).get("ep_size", 1))),
        sampling=_sampling_from_dict(d.get("sampling")),
        spec_decode=_spec_from_dict(d.get("spec_decode")),
        prefix_caching=_prefix_from_dict(d.get("prefix_caching")),
        quant=str(d.get("quant", "bf16")),
        quant_explicit="quant" in d,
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
    hw_d = d.get("hardware") or {}
    hw = HardwareConfig(
        interconnect_bw_gbps=float(hw_d.get("interconnect_bw_gbps", 0.0)),
        topology=str(hw_d.get("topology", "single")),
    )
    return SimConfig(
        backend_name=str(d.get("backend", "h200")),
        cpu=cpu,
        framework=framework_from_dict(d.get("framework")),
        infer=infer,
        hardware=hw,
        gpu_yaml=d.get("gpu_yaml"),
        calib_yaml=d.get("calib_yaml"),
    )
