"""仿真配置体系。

ParallelConfig 承载并行切分语义（world/total_cards 派生与校验），FrameworkConfig
聚合框架开关、公共并行字段和 Prefill/Decode 阶段覆盖，SimConfig 是一次仿真的顶层配置；
下半部分为 yaml 配置 dict → dataclass 的装载函数。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from ..model import structure

from .. import backends
from .calibration import load_calibration

VALID_FRAMEWORKS = ("vllm", "sglang")
VALID_QUANTS = ("bf16", "fp16", "fp8", "fp4", "int8", "int4")


@dataclass
class BatchConfig:
    """批处理配置，对应推理引擎的 max_num_seqs / max_num_batched_tokens 等调度参数。"""
    num_requests: int = 100 # 总请求数
    max_num_seqs: int = 64 # 单次step最大的请求数
    max_num_batched_tokens: int = 8192 # 单batch最大token长度
    scheduling: str = "fcfs"


@dataclass
class ChunkedPrefillConfig:
    """chunked prefill 开关与单次 prefill 的 token 块大小（长 prompt 切块，与 decode 混批）。"""
    enabled: bool = True
    chunk_size_tokens: int = 2048
    pp_overlap: bool = True

    def __post_init__(self):
        if not isinstance(self.pp_overlap, bool) or self.chunk_size_tokens < 1:
            raise ValueError('pp_overlap 必须是布尔值，chunk_size_tokens 必须为正数')


@dataclass
class SpecDecodeConfig:
    """投机解码配置：每步起草 token 数与 draft 命中率决定期望加速比。"""
    enabled: bool = False
    num_spec_tokens: int = 3
    draft_hit_rate: float = 0.8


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
    """框架层配置：framework 名称、批处理/优化开关、阶段并行维度与量化方式。

    tp/pp/dp/pcp/dcp/ep 为公共 ParallelConfig 的扁平字段，`phase_parallel` 可为
    Prefill/Decode 覆盖字段；quant_explicit 标记配置中是否显式指定 quant。
    """
    framework: str = "vllm"
    batch: BatchConfig = field(default_factory=BatchConfig)
    chunked_prefill: ChunkedPrefillConfig = field(default_factory=ChunkedPrefillConfig)
    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    ep_size: int = 1
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    spec_decode: SpecDecodeConfig = field(default_factory=SpecDecodeConfig)
    prefix_caching: PrefixCachingConfig = field(default_factory=PrefixCachingConfig)
    quant: str = "bf16"
    quant_explicit: bool = False
    max_model_len: int | None = None
    enable_sp: bool = False
    sp_min_tokens: int = 1
    pcp_size: int = 1
    dcp_size: int = 1
    # 可选的阶段覆盖。未声明的字段继承 framework.parallel 的公共值。
    phase_parallel: dict[str, dict] = field(default_factory=dict, repr=False)

    def parallel_for(self, *, prefill: bool) -> structure.ParallelConfig:
        """返回指定阶段的并行配置；阶段覆盖只替换显式字段。"""
        values = {
            'tp_size': self.tp_size,
            'pp_size': self.pp_size,
            'dp_size': self.dp_size,
            'ep_size': self.ep_size,
            'enable_sp': self.enable_sp,
            'sp_min_tokens': self.sp_min_tokens,
            'pcp_size': self.pcp_size,
            'dcp_size': self.dcp_size,
        }
        phase = 'prefill' if prefill else 'decode'
        values.update(self.phase_parallel.get(phase, {}))
        return structure.ParallelConfig(framework=self.framework, **values)

    @property
    def parallel(self) -> structure.ParallelConfig:
        """默认返回 Prefill 配置；阶段代码应使用 parallel_for。"""
        return self.parallel_for(prefill=True)

    def phase_config(self, *, prefill: bool) -> "FrameworkConfig":
        """返回只含一个阶段并行配置的 FrameworkConfig。

        模型 builder 需要把阶段 TP/EP 传入层构造器，以便每个阶段独立切分权重；
        其余框架、批处理和量化设置保持共享。
        """
        par = self.parallel_for(prefill=prefill)
        return replace(
            self,
            tp_size=par.tp_size,
            pp_size=par.pp_size,
            dp_size=par.dp_size,
            ep_size=par.ep_size,
            enable_sp=par.enable_sp,
            sp_min_tokens=par.sp_min_tokens,
            pcp_size=par.pcp_size,
            dcp_size=par.dcp_size,
            phase_parallel={},
        )

    def __post_init__(self):
        if self.framework not in VALID_FRAMEWORKS:
            raise ValueError(f"framework must be one of {VALID_FRAMEWORKS}, got {self.framework}")
        if self.quant not in VALID_QUANTS:
            raise ValueError(f"quant must be one of {VALID_QUANTS}, got {self.quant}")
        self.parallel  # trigger Prefill validation
        self.parallel_for(prefill=False)  # trigger Decode validation


@dataclass(frozen=True)
class PhaseInput:
    """可选的阶段覆盖；Decode 的 input_tokens 是生成开始前已有的上下文。"""
    input_tokens: int | None = None
    num_requests: int | None = None

    def __post_init__(self):
        for value in (self.input_tokens, self.num_requests):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError('阶段 input_tokens 和 num_requests 必须为正整数')


@dataclass
class InferConfig:
    """两阶段独立覆盖，未设置时分别回退到公共输入长度和 batch.num_requests。"""
    input_tokens: int = 512
    output_tokens: int = 256
    prefill: PhaseInput = field(default_factory=PhaseInput)
    decode: PhaseInput = field(default_factory=PhaseInput)

    def resolve(self, fw, *, prefill: bool) -> tuple[int, int]:
        phase = self.prefill if prefill else self.decode
        length = phase.input_tokens or self.input_tokens
        requests = phase.num_requests or fw.batch.num_requests
        if min(length, requests, fw.batch.max_num_seqs, fw.batch.max_num_batched_tokens) < 1:
            raise ValueError('请求数、批容量和输入长度须为正数')
        return length, requests


@dataclass
class SimConfig:
    """已装载的场景；硬件配置及其默认值由后端独立管理。"""
    framework: FrameworkConfig = field(default_factory=FrameworkConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    hardware: backends.HardwareConfig = field(default_factory=backends.HardwareConfig)
    calibration: dict = field(default_factory=load_calibration)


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
        pp_overlap=d.get('pp_overlap', True),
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


def _parallel_values(cfg: dict, label: str) -> dict:
    sizes = {'tp_size', 'pp_size', 'dp_size', 'ep_size', 'pcp_size', 'dcp_size', 'sp_min_tokens'}
    if not isinstance(cfg, dict):
        raise ValueError(f'{label} 必须是映射')
    unknown = cfg.keys() - sizes - {'enable_sp'}
    if unknown:
        raise ValueError(f'未知 {label} 字段: {sorted(unknown)}')
    enabled = cfg.get('enable_sp', False)
    if not isinstance(enabled, bool):
        raise ValueError('enable_sp must be true or false')
    return dict({key: int(cfg[key]) for key in sizes if key in cfg}, enable_sp=enabled)


def _parallel_from_dict(cfg: dict) -> tuple[dict, dict[str, dict]]:
    """解析公共并行字段及可选的 Prefill/Decode 阶段覆盖。"""
    if not isinstance(cfg, dict):
        raise ValueError('framework.parallel 必须是映射')
    phases = {'prefill', 'decode'}
    common_cfg = {key: value for key, value in cfg.items() if key not in phases}
    common = _parallel_values(common_cfg, 'framework.parallel')
    phase_parallel = {}
    for phase in phases:
        if phase not in cfg:
            continue
        values = _parallel_values(cfg[phase], f'framework.parallel.{phase}')
        if 'enable_sp' not in cfg[phase]:
            values.pop('enable_sp', None)
        phase_parallel[phase] = values
    return common, phase_parallel


def framework_from_dict(d: dict) -> FrameworkConfig:
    """只从 framework.parallel 装载并行字段；合法性由模型侧 ParallelConfig 检查。"""
    d = d or {}
    unknown = d.keys() - {'name', 'batch', 'chunked_prefill', 'parallel', 'sampling', 'spec_decode',
                          'prefix_caching', 'quant', 'max_model_len'}
    if unknown:
        raise ValueError(f'未知 framework 字段: {sorted(unknown)}；并行设置应写入 framework.parallel')
    parallel, phase_parallel = _parallel_from_dict(d.get('parallel', {}))
    return FrameworkConfig(
        framework=str(d.get("name", "vllm")),
        batch=_batch_from_dict(d.get("batch")),
        chunked_prefill=_chunk_from_dict(d.get("chunked_prefill")),
        phase_parallel=phase_parallel,
        **parallel,
        sampling=_sampling_from_dict(d.get("sampling")),
        spec_decode=_spec_from_dict(d.get("spec_decode")),
        prefix_caching=_prefix_from_dict(d.get("prefix_caching")),
        quant=str(d.get("quant", "bf16")),
        quant_explicit="quant" in d,
        max_model_len=d.get("max_model_len"),
    )


def sim_config_from_dict(d: dict, *, gpu_yaml=None, cpu_yaml=None) -> SimConfig:
    """装配场景；命令行硬件文件原样交给后端解析。"""
    unknown = d.keys() - {'model', 'hardware', 'framework', 'infer', 'calib_yaml', 'search'}
    if unknown:
        raise ValueError(f'未知场景字段: {sorted(unknown)}；硬件设置应写入 hardware 块')
    hardware = backends.HardwareConfig.from_dict(d.get('hardware', {}), gpu_yaml=gpu_yaml, cpu_yaml=cpu_yaml)
    infer_d = d.get("infer") or {}
    infer = InferConfig(
        input_tokens=int(infer_d.get("input_tokens", 512)),
        output_tokens=int(infer_d.get("output_tokens", 256)),
        prefill=PhaseInput(**(infer_d.get('prefill') or {})),
        decode=PhaseInput(**(infer_d.get('decode') or {})),
    )
    return SimConfig(framework=framework_from_dict(d.get('framework')), infer=infer,
                     hardware=hardware, calibration=load_calibration(d.get('calib_yaml')))
