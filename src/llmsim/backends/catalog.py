"""硬件目录与 CPU 调度参数；内置资源随 backends 包安装。"""
from __future__ import annotations

from functools import lru_cache

from .spec import CpuOverheadSpec, GPUSpec
from .gpu import resolve_peak_profile
from ..util import load_resource_yaml, load_yaml

# GPUSpec 已知字段；YAML 条目中其余键全部收进 extra 透传，不丢弃
_KNOWN_FIELDS = {"tflops_bf16", "tflops_fp16", "tflops_fp4", "tflops_fp8_mult", "tflops_int8_mult",
                 "mem_bw_gbps", "vram_per_card_gb", "interconnect_bw_gbps"}


def load_gpu_catalog(yaml_path=None) -> dict[str, GPUSpec]:
    """自定义目录完整替换内置目录，不回退到其他设备。"""
    data = load_yaml(yaml_path) if yaml_path else load_resource_yaml(__package__, "gpu_backends.yaml")
    raw = data.get("backends") if isinstance(data, dict) else None
    if not isinstance(raw, dict) or not raw:
        raise ValueError("GPU 目录必须包含非空 backends 映射")
    out: dict[str, GPUSpec] = {}
    for key, cfg in raw.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"backends.{key} 必须是设备规格映射")
        cfg = resolve_peak_profile(cfg)
        extra = {k: v for k, v in cfg.items() if k not in _KNOWN_FIELDS}
        if cfg.get('tflops_bf16') is None:
            raise ValueError(f'backends.{key} 缺少 tflops_bf16 或有效的 peak_profile')
        # 仅传显式字段；精度倍率和带宽等默认值只在 GPUSpec 定义。
        values = {k: float(cfg[k]) for k in _KNOWN_FIELDS if k in cfg and cfg[k] is not None}
        out[key] = GPUSpec(name=cfg.get('name', key), extra=extra, **values)
    return out


def load_cpu_overhead(yaml_path=None, *, cpu=None) -> CpuOverheadSpec:
    """命令行文件替代场景 CPU 块；未指定的字段从包内默认值补齐。"""
    data = load_resource_yaml(__package__, "cpu_scheduler.yaml")
    overrides = load_yaml(yaml_path) if yaml_path else cpu
    if overrides is not None:
        if not isinstance(overrides, dict) or overrides.keys() - data.keys():
            raise ValueError(f"CPU 配置仅支持 {sorted(data)}")
        data.update(overrides)
    return CpuOverheadSpec(int(data["num_sched_cores"]), float(data["sched_cost_us_per_step"]),
                           float(data["us_per_token_cpu"]))


@lru_cache(maxsize=1)
def _default_catalog() -> dict[str, GPUSpec]:
    """仅首次查询设备时读取内置 YAML，导入配置类不触发文件 IO。"""
    return load_gpu_catalog()


def get_gpu(name: str, catalog=None, yaml_path=None) -> GPUSpec:
    """按名（大小写不敏感）取 GPU 规格。

    catalog 缺省时按需加载并缓存内置目录；yaml_path 给定则重新装载自定义目录。
    """
    if catalog is None:
        catalog = _default_catalog() if yaml_path is None else load_gpu_catalog(yaml_path)
    key = name.lower()
    if key not in catalog:
        raise ValueError(f"unknown GPU backend '{name}'; known: {sorted(catalog)}")
    return catalog[key]


def list_backend_names() -> list[str]:
    return sorted(_default_catalog())
