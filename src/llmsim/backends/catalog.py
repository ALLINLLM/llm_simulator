"""GPU 后端目录与 CPU 调度开销配置装载。

默认读包内置 gpu_backends.yaml / cpu_scheduler.yaml，支持用自定义 YAML 覆盖
（自定义 yaml 的顶层键整体替换内置同名键）。
"""
from __future__ import annotations

from .spec import CpuOverheadSpec, GPUSpec
from ..config.gpu import resolve_peak_profile
from ..util.io import load_yaml, load_yaml_merge, pkg_config_path

# GPUSpec 已知字段；YAML 条目中其余键全部收进 extra 透传，不丢弃
_KNOWN_FIELDS = {"tflops_bf16", "tflops_fp16", "tflops_fp4", "tflops_fp8_mult", "tflops_int8_mult",
                 "mem_bw_gbps", "vram_per_card_gb", "interconnect_bw_gbps"}


def load_gpu_catalog(yaml_path=None) -> dict[str, GPUSpec]:
    """装载 GPU 后端目录 → {key: GPUSpec}。

    yaml_path 单独给定且自身无 backends 条目时，按顶层键合并内置目录；
    注意合并是顶层 dict.update（yaml_path 的 backends 键若存在会整体覆盖内置）。
    缺省数值字段回落到 GPUSpec 的 dataclass 默认值。
    """
    if yaml_path:
        base = load_yaml(yaml_path)
        raw = base.get("backends", {})
        if not raw:
            base = load_yaml_merge(pkg_config_path("gpu_backends.yaml"), yaml_path)
            raw = base.get("backends", {})
    else:
        raw = load_yaml(pkg_config_path("gpu_backends.yaml")).get("backends", {})
    out: dict[str, GPUSpec] = {}
    for key, cfg in raw.items():
        if not isinstance(cfg, dict):
            continue
        cfg = resolve_peak_profile(cfg)
        extra = {k: v for k, v in cfg.items() if k not in _KNOWN_FIELDS}
        out[key] = GPUSpec(
            name=cfg.get("name", key),
            tflops_fp4=float(cfg["tflops_fp4"]) if cfg.get("tflops_fp4") is not None else None,
            tflops_bf16=float(cfg.get("tflops_bf16", 0.0)),
            tflops_fp16=float(cfg.get("tflops_fp16", 0.0)),
            tflops_fp8_mult=float(cfg.get("tflops_fp8_mult", 2.0)),
            tflops_int8_mult=float(cfg.get("tflops_int8_mult", 2.0)),
            mem_bw_gbps=float(cfg.get("mem_bw_gbps", 0.0)),
            vram_per_card_gb=float(cfg.get("vram_per_card_gb", 0.0)),
            interconnect_bw_gbps=float(cfg.get("interconnect_bw_gbps", 900.0)),
            extra=extra,
        )
    return out


def load_cpu_overhead(yaml_path=None) -> CpuOverheadSpec:
    """装载 CPU 调度开销配置；yaml_path 缺省时使用包内置 cpu_scheduler.yaml。"""
    data = load_yaml(yaml_path) if yaml_path else load_yaml(pkg_config_path("cpu_scheduler.yaml"))
    return CpuOverheadSpec(
        num_sched_cores=int(data.get("num_sched_cores", 8)),
        sched_cost_us_per_step=float(data.get("sched_cost_us_per_step", 50.0)),
        us_per_token_cpu=float(data.get("us_per_token_cpu", 1.0)),
    )


GPU_CATALOG: dict[str, GPUSpec] = load_gpu_catalog()


def get_gpu(name: str, catalog=None, yaml_path=None) -> GPUSpec:
    """按名（大小写不敏感）取 GPU 规格。

    catalog 缺省时用模块级 GPU_CATALOG；yaml_path 给定则重新装载自定义目录。
    """
    if catalog is None:
        catalog = GPU_CATALOG if yaml_path is None else load_gpu_catalog(yaml_path)
    key = name.lower()
    if key not in catalog:
        raise ValueError(f"unknown GPU backend '{name}'; known: {sorted(catalog)}")
    return catalog[key]


def list_backend_names() -> list[str]:
    return sorted(GPU_CATALOG)
