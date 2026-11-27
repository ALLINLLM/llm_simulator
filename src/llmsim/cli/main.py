from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from .. import __version__
from ..backends import get_gpu, load_cpu_overhead, load_gpu_catalog
from ..deploy.generator import DeployPlan, deploy_plan_to_text, gen_deploy
from ..graph.builder import build_graph
from ..graph.dump import dump_dot, dump_json
from ..graph.infershape import infer_shapes
from ..model.resolver import load_meta, resolve_model
from ..sim.config import SimConfig, sim_config_from_dict
from ..sim.engine import analysis_to_dict, issue_levels, run_analysis
from ..sim.memory import load_calibration
from ..util.io import OptionalDependencyError, dump_json as dump_json_path, dump_yaml, format_gb, load_yaml


def try_import_torch() -> bool:
    try:
        importlib.import_module("torch")
        return True
    except ImportError:
        return False


def _sim_from_cfg(cfg, gpu_yaml=None, cpu_yaml=None) -> SimConfig:
    sc = sim_config_from_dict(cfg)
    if gpu_yaml:
        sc.gpu_yaml = gpu_yaml
    if cpu_yaml:
        sc.cpu = load_cpu_overhead(cpu_yaml)
    return sc


def _report_text(result) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append(f"llmsim analysis — {result.meta.architecture}")
    lines.append("=" * 60)
    lines.append(f"model: {result.meta.model_type} | params ~{result.meta.n_params:,} | dtype {result.fw.quant}")
    lines.append(f"gpu backend: {result.gpu.name} "
                 f"({result.gpu.tflops_bf16:.0f} TFLOPS bf16, {result.gpu.mem_bw_gbps:.0f} GB/s, "
                 f"{result.gpu.vram_per_card_gb:.0f} GB/card)")
    lines.append(f"framework: {result.fw.framework} | tp={result.fw.tp_size} pp={result.fw.pp_size} "
                 f"| chunked_prefill={result.fw.chunked_prefill.enabled} "
                 f"(chunk={result.fw.chunked_prefill.chunk_size_tokens})")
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
    for w in result.warnings:
        lines.append(f"[warn] {w}")
    return "\n".join(lines)


def _build_and_infer(sc, meta, expand):
    g = build_graph(meta, tp_size=sc.framework.tp_size, expand=expand)
    issues = infer_shapes(g, batch=2, seq=sc.infer.input_tokens)
    return g, issues


def _write_outputs(outdir, g, issues, result=None):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dump_json(g, outdir, issues)
    dump_dot(g, outdir)
    if result is not None:
        dump_yaml(analysis_to_dict(result), outdir / "report.yaml")
        dump_json_path(analysis_to_dict(result), outdir / "report.json")
        (outdir / "report.txt").write_text(_report_text(result))


def _cmd_analyze(args) -> int:
    cfg = load_yaml(args.config)
    sc = _sim_from_cfg(cfg, args.gpu_yaml, args.cpu_yaml)
    resolved = resolve_model(cfg["model"], sources=("local", "huggingface", "modelscope"))
    meta = load_meta(resolved)
    gpu = get_gpu(sc.backend_name, yaml_path=sc.gpu_yaml)
    g, issues = _build_and_infer(sc, meta, expand=args.expand)
    calib = load_calibration(sc.calib_yaml)
    result = run_analysis(meta, sc.framework, gpu, sc.cpu, sc.infer, calib, issues)
    _write_outputs(args.outdir, g, issues, result)
    levels = issue_levels(issues)
    print(_report_text(result))
    print(f"[graph] issues: {levels}")
    print(f"[written] {Path(args.outdir) / 'report.txt'}, graph.json, graph.dot")
    return 0 if levels.get("error", 0) == 0 else 1


def _cmd_infershape(args) -> int:
    cfg = load_yaml(args.config)
    sc = _sim_from_cfg(cfg, args.gpu_yaml, args.cpu_yaml)
    resolved = resolve_model(cfg["model"], sources=("local", "huggingface", "modelscope"))
    meta = load_meta(resolved)
    g, issues = _build_and_infer(sc, meta, expand=args.expand)
    _write_outputs(args.outdir, g, issues)
    for i in issues:
        print(f"[{i.level}] {i.op}: {i.message}")
    levels = issue_levels(issues)
    print(f"total issues: {levels}")
    print(f"[written] {Path(args.outdir) / 'graph.json'}, graph.dot")
    return 0 if levels.get("error", 0) == 0 else 1


def _cmd_list_backends(args) -> int:
    print("known GPU backends:")
    catalog = load_gpu_catalog(getattr(args, "gpu_yaml", None))
    for name in sorted(catalog):
        spec = catalog[name]
        print(f"  {name:<8} {spec.name:<14} "
              f"{spec.tflops_bf16:>7.0f} TFLOPS  {spec.mem_bw_gbps:>5.0f} GB/s  "
              f"{spec.vram_per_card_gb:>5.1f} GB")
    return 0


def _cmd_gen_deploy(args) -> int:
    cfg = load_yaml(args.config)
    sc = _sim_from_cfg(cfg, args.gpu_yaml, args.cpu_yaml)
    resolved = resolve_model(cfg["model"], sources=("local", "huggingface", "modelscope"))
    meta = load_meta(resolved)
    plan = gen_deploy(cfg.get("model"), meta, sc.framework, framework=args.framework)
    print("=" * 60)
    print(f"framework: {plan.framework}")
    print("command:")
    print("  " + plan.command)
    for n in plan.notes:
        print(f"# {n}")
    if args.shell:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        sh = outdir / "deploy.sh"
        sh.write_text(f"#!/usr/bin/env bash\n{plan.command}\n"
                      + "".join(f"# {n}\n" for n in plan.notes))
        print(f"[written] {sh}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llmsim",
        description="LLM deployment modeling & analysis for vLLM/sglang")
    p.add_argument("--version", action="version", version=f"llmsim {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="run full analysis (report + graph)")
    a.add_argument("-c", "--config", required=True)
    a.add_argument("-o", "--outdir", default=".")
    a.add_argument("--trace", action="store_true")
    a.add_argument("--expand", action="store_true")
    a.add_argument("--gpu-yaml")
    a.add_argument("--cpu-yaml")
    a.add_argument("--calib-yaml")
    a.set_defaults(func=_cmd_analyze)

    i = sub.add_parser("infershape", help="build graph + infer shapes + dump")
    i.add_argument("-c", "--config", required=True)
    i.add_argument("-o", "--outdir", default=".")
    i.add_argument("--trace", action="store_true")
    i.add_argument("--expand", action="store_true")
    i.add_argument("--gpu-yaml")
    i.add_argument("--cpu-yaml")
    i.set_defaults(func=_cmd_infershape)

    l = sub.add_parser("list-backends", help="list known GPU backends")
    l.add_argument("--gpu-yaml")
    l.set_defaults(func=_cmd_list_backends)

    d = sub.add_parser("gen-deploy", help="generate vLLM/sglang launch command")
    d.add_argument("-c", "--config", required=True)
    d.add_argument("--framework", choices=["vllm", "sglang"], default=None)
    d.add_argument("--shell", action="store_true")
    d.add_argument("-o", "--outdir", default=".")
    d.add_argument("--gpu-yaml")
    d.add_argument("--cpu-yaml")
    d.set_defaults(func=_cmd_gen_deploy)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except OptionalDependencyError as e:
        print(f"error: optional dependency missing: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - CLI boundary
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
