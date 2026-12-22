"""llmsim CLI 入口：analyze / infershape / list-backends / gen-deploy 四个子命令。

各 _cmd_* 只是薄封装：把 argparse 参数交给 SIMEngine 或独立工具，
返回码即进程退出码。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from llmsim import __version__
from llmsim.backends import load_gpu_catalog
from llmsim.deploy.generator import gen_deploy
from llmsim.engine import SIMEngine
import faulthandler
faulthandler.enable()


def _cmd_analyze(args) -> int:
    """完整分析子命令：报告（txt/yaml/json）+ 图 dump，返回码透传 error 数。"""
    sim_engine = SIMEngine(config=args.config, gpu_yaml=args.gpu_yaml, cpu_yaml=args.cpu_yaml, expand=args.expand, outdir=args.outdir)
    return sim_engine.write_outputs()

def _cmd_list_backends(args) -> int:
    """列出内置/自定义 GPU 后端规格表（TFLOPS / 带宽 / 单卡显存）。"""
    print("known GPU backends:")
    catalog = load_gpu_catalog(getattr(args, "gpu_yaml", None))
    print("  Dense TFLOPS per GPU (- = not configured)")
    print(f"  {'name':<8} {'Product':<16} {'Architecture':<16} "
          f"{'BF16':>8} {'FP8':>8} {'FP4':>8} {'GB/s':>8} {'HBM(GB)':>8}")
    for name, spec in sorted(catalog.items()):
        fp4 = '-' if spec.tflops_fp4 is None else f'{spec.tflops_fp4:.1f}'
        print(f"  {name:<8} {spec.name:<16} {spec.extra.get('architecture', '-')!s:<16} "
              f"{spec.tflops_bf16:>8.1f} {spec.effective_tflops('fp8'):>8.1f} "
              f"{fp4:>8} {spec.mem_bw_gbps:>8.0f} {spec.vram_per_card_gb:>8.1f}")
    return 0

def _cmd_infershape(args) -> int:
    """计算图重建 + 形状推断子命令：只 dump graph.json/graph.dot，不跑分析。"""
    sim_engine = SIMEngine(config=args.config, gpu_yaml=args.gpu_yaml,
                           cpu_yaml=args.cpu_yaml, expand=args.expand,
                           outdir=args.outdir)
    return sim_engine.write_graph()

def _cmd_gen_deploy(args) -> int:
    """生成 vLLM/sglang 启动命令；--shell 时落盘 deploy.sh（命令 + 注释说明）。"""
    sim_engine = SIMEngine(config=args.config, gpu_yaml=args.gpu_yaml, cpu_yaml=args.cpu_yaml, expand=args.expand, outdir=args.outdir)
    plan = gen_deploy(sim_engine.sim_worker.cfg.get("model"), sim_engine.sim_worker.meta,
                      sim_engine.sim_worker.sc.framework, framework=args.framework,
                      total_params=sim_engine.sim_worker.archprofile_obj.weight_stats.total_params)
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
    """组装子命令解析器；--gpu-yaml/--cpu-yaml/--expand 在多数子命令中通用。"""
    p = argparse.ArgumentParser(
        prog="llmsim",
        description="LLM deployment modeling & analysis for vLLM/sglang")
    p.add_argument("--version", action="version", version=f"llmsim {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="run full analysis (report + graph)")
    a.add_argument("-c", "--config", required=True)
    a.add_argument("-o", "--outdir", default=".")
    a.add_argument("--expand", action="store_true")
    a.add_argument("--gpu-yaml")
    a.add_argument("--cpu-yaml")
    a.set_defaults(func=_cmd_analyze)

    i = sub.add_parser("infershape", help="build graph and dump graph.json only")
    i.add_argument("-c", "--config", required=True)
    i.add_argument("-o", "--outdir", default=".")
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
    d.add_argument("--expand", action="store_true")
    d.add_argument("--gpu-yaml")
    d.add_argument("--cpu-yaml")
    d.set_defaults(func=_cmd_gen_deploy)
    return p

def main(argv: list[str] | None = None) -> int:
    """CLI 主入口：子命令 handler 的返回值直接作为进程退出码。"""
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
