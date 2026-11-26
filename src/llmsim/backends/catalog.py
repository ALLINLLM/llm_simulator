from __future__ import annotations

from .spec import CpuOverheadSpec, GPUSpec
from ..util.io import load_yaml, load_yaml_merge, pkg_config_path

_KNOWN_FIELDS = {"tflops_bf16", "tflops_fp16", "tflops_fp8_mult", "tflops_int8_mult",
                 "mem_bw_gbps", "vram_per_card_gb", "interconnect_bw_gbps"}


def load_gpu_catalog(yaml_path=None) -> dict[str, GPUSpec]:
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
        extra = {k: v for k, v in cfg.items() if k not in _KNOWN_FIELDS}
        out[key] = GPUSpec(
            name=cfg.get("name", key),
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
    data = load_yaml(yaml_path) if yaml_path else load_yaml(pkg_config_path("cpu_scheduler.yaml"))
    return CpuOverheadSpec(
        num_sched_cores=int(data.get("num_sched_cores", 8)),
        sched_cost_us_per_step=float(data.get("sched_cost_us_per_step", 50.0)),
        us_per_token_cpu=float(data.get("us_per_token_cpu", 1.0)),
    )


GPU_CATALOG: dict[str, GPUSpec] = load_gpu_catalog()


def get_gpu(name: str, catalog=None, yaml_path=None) -> GPUSpec:
    if catalog is None:
        catalog = GPU_CATALOG if yaml_path is None else load_gpu_catalog(yaml_path)
    key = name.lower()
    if key not in catalog:
        raise ValueError(f"unknown GPU backend '{name}'; known: {sorted(catalog)}")
    return catalog[key]


def list_backend_names() -> list[str]:
    return sorted(GPU_CATALOG)
