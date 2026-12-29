"""硬件选型、CPU、互联与设备标定。不依赖框架或模型。"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from .catalog import load_cpu_overhead
from .spec import CpuOverheadSpec, GPUSpec
from ..util import load_resource_yaml, load_yaml


@dataclass(frozen=True)
class HardwareCalibration:
    compute_utilization: float
    per_backend: dict[str, float]
    hbm_utilization: float
    link_utilization: float
    link_latency_us: float

    def __post_init__(self):
        rates = (self.compute_utilization, self.hbm_utilization, self.link_utilization,
                 *self.per_backend.values())
        if not all(0 < rate <= 1 for rate in rates):
            raise ValueError('设备利用率必须在 (0, 1] 内')
        if not isfinite(self.link_latency_us) or self.link_latency_us < 0:
            raise ValueError('link_latency_us 必须为非负有限值')

    @classmethod
    def load(cls, yaml_path=None) -> HardwareCalibration:
        data = load_resource_yaml(__package__, 'calibration.yaml')
        if yaml_path:
            overrides = load_yaml(yaml_path)
            if not isinstance(overrides, dict) or overrides.keys() - data.keys():
                raise ValueError(f'硬件校准仅支持 {sorted(data)}')
            data.update(overrides)
        devices = data.pop('per_backend')
        if not isinstance(devices, dict):
            raise ValueError('per_backend 必须是设备显示名到利用率的映射')
        return cls(per_backend={k: float(v) for k, v in devices.items()},
                   **{k: float(v) for k, v in data.items()})


@dataclass
class HardwareConfig:
    """场景 hardware 块；topology 是标签，不推导带宽。"""
    backend: str = 'h200'
    gpu_yaml: str | None = None
    cpu: CpuOverheadSpec = field(default_factory=load_cpu_overhead)
    calibration: HardwareCalibration = field(default_factory=HardwareCalibration.load)
    interconnect_bw_gbps: float = 0.0
    topology: str = 'single'

    def __post_init__(self):
        if self.topology not in ('single', 'nvlink', 'ib', 'multi-node'):
            raise ValueError(f'unknown topology {self.topology!r}')
        if not isfinite(self.interconnect_bw_gbps) or self.interconnect_bw_gbps < 0:
            raise ValueError('interconnect_bw_gbps 必须为非负有限值')

    def link_bandwidth(self, gpu: GPUSpec) -> float:
        """所有计时和候选检查共用的卡间带宽（GB/s）。"""
        return self.interconnect_bw_gbps or gpu.interconnect_bw_gbps

    @classmethod
    def from_dict(cls, data: dict, *, gpu_yaml=None, cpu_yaml=None) -> HardwareConfig:
        if not isinstance(data, dict):
            raise ValueError('hardware 必须是映射')
        unknown = data.keys() - {'backend', 'gpu_yaml', 'cpu', 'calib_yaml', 'interconnect_bw_gbps', 'topology'}
        if unknown:
            raise ValueError(f'未知 hardware 字段: {sorted(unknown)}')
        return cls(backend=str(data.get('backend', cls.backend)),
                   gpu_yaml=gpu_yaml or data.get('gpu_yaml'),
                   cpu=load_cpu_overhead(cpu_yaml, cpu=data.get('cpu')),
                   calibration=HardwareCalibration.load(data.get('calib_yaml')),
                   interconnect_bw_gbps=float(data.get('interconnect_bw_gbps', cls.interconnect_bw_gbps)),
                   topology=data.get('topology', cls.topology))
