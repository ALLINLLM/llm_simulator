"""llmsim CLI 入口：analyze / profile / infershape / search / list-backends / gen-deploy。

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
from llmsim.worker.worker import SIMWorker


def _cmd_engine(args) -> int:
    engine = SIMEngine(args.config, args.gpu_yaml, args.cpu_yaml, args.expand, args.outdir)
    return args.run(engine)


def _cmd_search(args) -> int:
    from llmsim.deploy.search import search_deployments
    from llmsim.util import dump_json

    worker = SIMWorker(args.config, args.gpu_yaml, args.cpu_yaml, False)
    overrides = {key: getattr(args, key) for key in ('mode', 'world_size', 'prompt_tokens',
                 'max_ttft_ms', 'max_tpot_ms', 'min_tps') if getattr(args, key) is not None}
    try:
        result = search_deployments(worker, overrides)
    except ValueError as exc:
        print(f'[search] {exc}', file=sys.stderr)
        return 2
    path = dump_json(result, Path(args.outdir) / 'search.json')

    def layout(pool):
        return f"{pool['instances']}×(TP{pool['tp']} PP{pool['pp']} PCP{pool['pcp']} DCP{pool['dcp']})"

    for name, group in result['recommendations'].items():
        if name == 'overall' and len(result['recommendations']) == 2:
            continue
        print(f'[{name}]')
        if not group:
            print('  无满足约束的方案')
        for metric, plan in group.items():
            topology = layout(plan['prefill'])
            if plan['decode']:
                topology = (f"P={topology} D={layout(plan['decode'])} P:D={plan['pd_ratio']} "
                            f"(目标 {plan['target_p_per_d']:.3f}:1, 卡数比 {plan['pd_rank_ratio']})")
            print(f"  {metric}: {plan['ranks']} ranks, TTFT={plan['ttft_ms']:.3f} ms, "
                  f"TPOT={plan['tpot_ms']:.3f} ms, TPS={plan['tps']:.2f} | {topology}")
            if plan['decode']:
                print(f"    PD 供需比={plan['pd_balance_ratio']:.4f}, 瓶颈={plan['bottleneck']} | "
                      f"P/D/KV 容量 (RPS)={plan['prefill_rps']:.2f}/{plan['decode_rps']:.2f}/{plan['kv_transfer_rps']:.2f}, "
                      f"利用率={plan['prefill_capacity_utilization']:.2%}/{plan['decode_capacity_utilization']:.2%}/"
                      f"{plan['kv_transfer_capacity_utilization']:.2%}")
    print(f'[written] {path}')
    return 0 if result['status'] == 'ok' else 1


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


def _cmd_gen_deploy(args) -> int:
    """生成 vLLM/sglang 启动命令；--shell 时落盘 deploy.sh（命令 + 注释说明）。"""
    worker = SIMWorker(args.config, args.gpu_yaml, args.cpu_yaml, args.expand)
    plan = gen_deploy(worker.cfg["model"], worker.meta,
                      worker.sc.framework, framework=args.framework,
                      gpu_vendor=worker.gpu.extra.get('vendor'),
                      total_params=worker.archprofile_obj.weight_stats.total_params)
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

    for command, help_text, run in [
        ('analyze', 'run full analysis (report + graph)', SIMEngine.write_outputs),
        ('profile', 'estimate operator costs and hotspots in profile.xlsx', SIMEngine.write_profile),
        ('infershape', 'build graph and dump graph.json only', SIMEngine.write_graph),
    ]:
        parser = sub.add_parser(command, help=help_text)
        parser.add_argument('-c', '--config', required=True)
        parser.add_argument('-o', '--outdir', default='.')
        parser.add_argument('--expand', action='store_true')
        parser.add_argument('--gpu-yaml')
        parser.add_argument('--cpu-yaml')
        parser.set_defaults(func=_cmd_engine, run=run)

    search = sub.add_parser('search', help='recommend colocated and disaggregated deployments')
    search.add_argument('-c', '--config', required=True)
    search.add_argument('-o', '--outdir', default='.')
    search.add_argument('--gpu-yaml')
    search.add_argument('--cpu-yaml')
    search.add_argument('--mode', choices=['both', 'colocated', 'disaggregated'])
    search.add_argument('--world-size', '--ranks', type=int, nargs=2, metavar=('MIN', 'MAX'))
    search.add_argument('--prompt-tokens', type=int)
    search.add_argument('--max-ttft-ms', '--max-ttft', type=float)
    search.add_argument('--max-tpot-ms', '--max-tpot', type=float)
    search.add_argument('--min-tps', type=float)
    search.set_defaults(func=_cmd_search)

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
