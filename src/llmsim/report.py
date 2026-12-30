"""分析结果展示：文本和 JSON/YAML 共用同一份模拟结果。"""
from .sim.analysis import AnalysisResult
from .util import dataclass_dict, format_gb


def report_text(result: AnalysisResult) -> str:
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
        lines.append("[weights] full model")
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
    prefill_par = result.fw.parallel_for(prefill=True)
    decode_par = result.fw.parallel_for(prefill=False)
    lines.append(f"framework: {result.fw.framework} | prefill_tp={prefill_par.tp_size} "
                 f"decode_tp={decode_par.tp_size} "
                 f"| chunked_prefill={result.fw.chunked_prefill.enabled} "
                 f"(chunk={result.fw.chunked_prefill.chunk_size_tokens})")
    lines.append("[parallel]")
    for phase_name, par in (("Prefill", prefill_par), ("Decode", decode_par)):
        lines.append(f"  {phase_name:<7} tp={par.tp_size} pp={par.pp_size} dp={par.dp_size} "
                     f"pcp={par.pcp_size} dcp={par.dcp_size} ep={par.ep_size} sp={par.sp_size}")
        if par.ep_enabled:
            lines.append(f"  {phase_name:<7} DP replicas per expert pool: {par.ep_dp_size}")
        lines.append(f"  {phase_name:<7} world={par.world_size} total_cards={par.total_cards} per replica "
                     f"| deployment_cards={par.total_cards * par.dp_size}")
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
    lines.append(f"  Prefill       : requests={c.prefill_requests} input={c.prefill_input_tokens} batch/replica={c.prefill_batch}")
    lines.append(f"  Decode        : requests={c.decode_requests} input={c.decode_input_tokens} batch/replica={c.decode_batch}")
    lines.append(f"  prefill flops : {c.prefill_flops / 1e12:.2f} TFLOPs (all requests/replica, model estimate)")
    lines.append(f"  first batch   : {c.prefill_batch_flops / 1e12:.2f} TFLOPs")
    lines.append(f"  PP pipeline   : serial={c.prefill_serial_ms:.3f} ms overlap={c.pp_overlap_ms:.3f} ms")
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
