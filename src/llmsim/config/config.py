"""仿真配置体系。

ParallelConfig 承载并行切分语义（world/total_cards 派生与校验），FrameworkConfig
聚合框架开关与并行扁平字段，SimConfig 是一次仿真的顶层配置；下半部分为
yaml 配置 dict → dataclass 的装载函数。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..backends.spec import CpuOverheadSpec

VALID_FRAMEWORKS = ("vllm", "sglang")
VALID_QUANTS = ("bf16", "fp16", "fp8", "fp4", "int8", "int4")


@dataclass
class BatchConfig:
    """批处理配置，对应推理引擎的 max_num_seqs / max_num_batched_tokens 等调度参数。"""
    num_requests: int = 100
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 8192
    scheduling: str = "fcfs"


@dataclass
class ChunkedPrefillConfig:
    """chunked prefill 开关与单次 prefill 的 token 块大小（长 prompt 切块，与 decode 混批）。"""
    enabled: bool = True
    chunk_size_tokens: int = 2048


@dataclass
class SpecDecodeConfig:
    """投机解码配置：每步起草 token 数与 draft 命中率决定期望加速比。"""
    enabled: bool = False
    num_spec_tokens: int = 3
    draft_hit_rate: float = 0.8


@dataclass
class ParallelConfig:
    """并行切分配置。

    world_size = tp×cp 为单模型副本的切分卡数；DP 是整模型副本数，
    total_cards = world×pp（PP 阶段数计入卡数，DP 不计入）。EP 开启时必须
    覆盖整个并行世界；SP 与 TP 融合（vLLM 语义），恒有 sp_size == tp_size。
    """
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
        """单模型副本切分卡数：TP 与 CP 同属模型内切分，PP 在 total_cards 中另计。"""
        return self.tp_size * self.cp_size

    @property
    def total_cards(self) -> int:
        return self.world_size * self.pp_size   # dp replicates the whole model

    @property
    def ep_enabled(self) -> bool:
        return self.ep_size > 1


@dataclass
class HardwareConfig:
    """硬件互联配置：interconnect_bw_gbps=0 时回退 GPU 目录的卡间带宽；topology 决定通信模型。"""
    interconnect_bw_gbps: float = 0.0   # 0 -> fall back to gpu spec
    topology: str = "single"            # single | nvlink | ib | multi-node

    def __post_init__(self):
        if self.topology not in ("single", "nvlink", "ib", "multi-node"):
            raise ValueError(f"unknown topology '{self.topology}'")


@dataclass
class SamplingConfig:
    """采样与输出长度配置；system/reasoning_tokens 参与输入构造与 reasoning 分段耗时估算。"""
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
    """前缀缓存开关与命中率（命中前缀免重复 prefill 计算）。"""
    enabled: bool = True
    prefix_hit_ratio: float = 0.0


@dataclass
class FrameworkConfig:
    """框架层配置：framework 名称、批处理/优化开关、并行维度与量化方式。

    tp/pp/dp/cp/ep 为 ParallelConfig 的扁平字段，经 .parallel 聚合触发校验；
    quant_explicit 标记配置中是否显式指定 quant（未显式时采用 checkpoint 量化方式）。
    """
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
    """单请求推理规模：输入/输出 token 数，是 TTFT/TPOT 估算的基准 workload。"""
    input_tokens: int = 512
    output_tokens: int = 256


@dataclass
class SimConfig:
    """一次仿真的顶层配置：GPU 后端 + CPU 开销 + 框架/推理/硬件配置。

    gpu_yaml/calib_yaml 指向自定义覆盖文件（GPU 目录与校准系数）。
    """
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
    """从 framework 子块 dict 装载 FrameworkConfig。

    并行字段兼容两种写法：顶层 tp_size/pp_size/...（优先）与 parallel 子块。
    """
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
    """从顶层配置 dict 装载 SimConfig（backend/cpu/framework/infer/hardware 各子块）。"""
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
