"""IO 与报告工具。

yaml/json 读写、dataclass → 纯 dict 的递归转换、AnalysisResult 聚合与
文本报告渲染（report.txt）；report.json/yaml 共用 analysis_to_dict 的输出。
"""
from __future__ import annotations
import json
import yaml
from dataclasses import dataclass, field
from dataclasses import asdict, is_dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any


class OptionalDependencyError(RuntimeError):
    """Raised when an optional dependency (hf/modelscope/torch) is not installed."""


def _to_path(p: str | Path) -> Path:
    return Path(p)


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(_to_path(path).read_text())


def load_yaml_merge(*paths: str | Path) -> dict[str, Any]:
    """依次合并多个 yaml（后者覆盖前者）；注意是顶层 dict.update，非深层合并。"""
    merged: dict[str, Any] = {}
    for p in paths:
        merged.update(load_yaml(p))
    return merged


def dump_yaml(obj: dict, path: str | Path) -> Path:
    p = _to_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(obj, sort_keys=False))
    return p


def dump_json(obj: dict, path: str | Path) -> Path:
    p = _to_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def dataclass_dict(obj: Any, depth: int = 0) -> Any:
    """递归把 dataclass（含容器内元素）转成纯 dict，供 json/yaml 序列化；depth 上限防循环引用。"""
    if depth > 12:
        return {"__truncated__": True}
    if isinstance(obj, dict):
        return {k: dataclass_dict(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [dataclass_dict(v, depth + 1) for v in obj]
    if isinstance(obj, tuple):
        return [dataclass_dict(v, depth + 1) for v in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: dataclass_dict(v, depth + 1) for k, v in asdict(obj).items()}
    return obj


def pkg_config_path(name: str) -> Path:
    """包内置配置文件路径（llmsim/config/<name>，随 wheel 安装、离线可用）。"""
    return Path(files("llmsim").joinpath("config", name))  # type: ignore[arg-type]


def format_gb(gb: float) -> str:
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    return f"{gb * 1000:.2f} MB"


@dataclass
class AnalysisResult:
    """一次完整分析的结果聚合：模型元数据、架构档案、GPU/框架配置与显存/计算估算。

    字段用字符串前向引用声明，避免本模块与 model/sim 模块循环导入。
    """
    meta: "ModelMeta"
    archprofile_obj: "ArchProfile"
    gpu: "GPUSpec"
    fw: "FrameworkConfig"
    memory: "MemoryBreakdown"
    compute: "ComputeResult"
    warnings: list[str] = field(default_factory=list)
    

def report_text(result) -> str:
    """渲染人类可读报告（report.txt）：[weights]/[activation]/[parallel]/[memory]/[compute]/[sampling] 各段。"""
    fw = result.fw
    lines = []
    lines.append("=" * 60)
    lines.append(f"llmsim analysis — {result.meta.architecture}")
    lines.append("=" * 60)
    lines.append(f"model: {result.meta.model_type} | params ~{result.archprofile_obj.weight_stats.total_params:,} | dtype {result.fw.quant}")
    if getattr(result.meta, "reasoning_type", None):
        lines.append(f"  reasoning     : {result.meta.reasoning_type}")
    if result.archprofile_obj.weight_stats:
        ws = result.archprofile_obj.weight_stats
        lines.append("[weights]")
        for c in ws.components:
            lines.append(f"  {c.name:<16} {c.params:>15,}  {c.dtype:<5} "
                         f"{c.bytes / 1e9:>8.2f} GB")
        lines.append(f"  total params  : {ws.total_params:,} (main {ws.main_params:,})")
        lines.append(f"  active_excl_embed: {ws.active_excl_embed:,} excl embed")
        lines.append(f"  active_incl_embed: {ws.active_incl_embed:,} incl embed")
        lines.append(f"  scale overhead: {ws.scale_overhead_bytes / 1e6:.1f} MB")
    if result.archprofile_obj.weight_stats and getattr(result.archprofile_obj.weight_stats, "active_components", None):
        lines.append("[activation]")
        for c in result.archprofile_obj.weight_stats.active_components:
            lines.append(f"  {c['name']:<16} active {c['active_params']:>15,}  "
                         f"({c['frac'] * 100:5.1f}%)")
    lines.append(f"gpu backend: {result.gpu.name} "
                 f"({result.gpu.tflops_bf16:.0f} TFLOPS bf16, {result.gpu.mem_bw_gbps:.0f} GB/s, "
                 f"{result.gpu.vram_per_card_gb:.0f} GB/card)")
    lines.append(f"framework: {result.fw.framework} | tp={result.fw.tp_size} pp={result.fw.pp_size} "
                 f"| chunked_prefill={result.fw.chunked_prefill.enabled} "
                 f"(chunk={result.fw.chunked_prefill.chunk_size_tokens})")
    lines.append("[parallel]")
    par = result.fw.parallel
    lines.append(f"  tp={par.tp_size} pp={par.pp_size} dp={par.dp_size} "
                 f"cp={par.cp_size}({par.cp_mode}) ep={par.ep_size} sp={par.sp_size}(=tp)")
    lines.append(f"  world={par.world_size} total_cards={par.total_cards} "
                 f"| kv_cards_host={result.memory.per_card_detail.get('total_cards')}")
    lines.append("-" * 60)
    lines.append("[memory]")
    m = result.memory
    lines.append(f"  weights   : {format_gb(m.weights_gb)}")
    lines.append(f"  kv cache  : {format_gb(m.kv_cache_gb)}")
    lines.append(f"  activation: {format_gb(m.activation_gb)}")
    lines.append(f"  overhead  : {format_gb(m.overhead_gb)}")
    lines.append(f"  total     : {format_gb(m.total_gb)} vs {format_gb(m.vram_per_card_gb)}/card")
    lines.append(f"  fits single card: {m.fits_single} | cards needed: {m.cards_needed}")
    lines.append("[compute]")
    c = result.compute
    lines.append(f"  prefill flops : {c.prefill_flops / 1e12:.2f} TFLOPs")
    lines.append(f"  prefill time  : {c.prefill_time_s * 1000:.1f} ms")
    lines.append(f"  TTFT          : {c.ttft_s * 1000:.1f} ms")
    lines.append(f"  TPOT          : {c.tpot_ms:.2f} ms")
    lines.append(f"  throughput    : {c.throughput_tps:.1f} tokens/s (decode)")
    lines.append(f"  bound         : {'GPU' if c.gpu_bound else 'CPU'}")
    if c.reasoning_tokens:
        lines.append(f"  segments      : {c.reasoning_tokens} think tokens -> "
                     f"think {c.think_time_s*1000:.1f}ms, answer {c.answer_time_s*1000:.1f}ms")
    lines.append("[sampling]")
    lines.append(f"  beam          : {fw.sampling.beam_width}x | "
                 f"system {fw.sampling.system_tokens} | "
                 f"reasoning {fw.sampling.reasoning_tokens} | "
                 f"max_new {fw.sampling.max_new_tokens}")
    for w in result.warnings:
        lines.append(f"[warn] {w}")
    return "\n".join(lines)

def analysis_to_dict(result: AnalysisResult) -> dict:
    """AnalysisResult → 可 json/yaml 序列化的嵌套 dict（report.json/yaml 共用）。

    model.weights 附上 active_components；profile 类只保留 __name__（类对象不可序列化）。
    """
    model = dataclass_dict(result.meta)
    if result.archprofile_obj.weight_stats:
        ws = result.archprofile_obj.weight_stats
        w = dataclass_dict(ws)
        if hasattr(ws, "active_components"):
            w["active_components"] = ws.active_components
        model["weights"] = w
    if model["model_profile_cls"]:
        model["model_profile_cls"] = model["model_profile_cls"].__name__
    return {
        "model": model,
        "gpu": dataclass_dict(result.gpu),
        "framework": dataclass_dict(result.fw),
        "memory": dataclass_dict(result.memory),
        "compute": dataclass_dict(result.compute),
        "warnings": list(result.warnings),
    }
    
def issue_levels(issues) -> dict[str, int]:
    """按 level 聚合诊断条目计数（error/warn/info）。"""
    out = {"error": 0, "warn": 0, "info": 0}
    for i in issues or []:
        out[i.level] = out.get(i.level, 0) + 1
    return out


