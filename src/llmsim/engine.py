"""SIMEngine：编排层入口，串起配置装载 → 分析 → 报告/图输出。

上层只与 SIMEngine 打交道：analyze 走 write_outputs（完整报告 + 计算图），
infershape 走 write_graph（只 dump 图，不做性能分析）。
"""
from __future__ import annotations
from pathlib import Path
from llmsim.worker.worker import SIMWorker
from llmsim.graph.dump import dump_dot, dump_json, write_spec
from llmsim.report import report_text, issue_levels, analysis_to_dict
from llmsim.util import dump_yaml, dump_json as dump_json_path


class SIMEngine:
    """分析编排器：持有 SIMWorker（profile/估算）与输出目录。

    Worker 装配上下文，模型和模拟层完成估算；本类只负责产物落盘与返回码。
    """

    def __init__(self, config, gpu_yaml, cpu_yaml, expand, outdir):
        self.sim_worker = SIMWorker(config, gpu_yaml, cpu_yaml, expand)
        self.outdir = outdir

    def write_outputs(self):
        """analyze 主流程：跑完整分析并落盘全部产物。

        返回码语义：issues 中无 error 级返回 0，否则返回 1（供 CLI 透传）。
        """
        outdir = Path(self.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        graph = self.sim_worker.archprofile_obj.graph
        if graph is not None:
            dump_json(graph, outdir, self.sim_worker.issues)
            dump_dot(graph, outdir)
            write_spec(outdir, graph,
                       hardware=self.sim_worker.sc.hardware,
                       sampling=self.sim_worker.sc.framework.sampling,
                       parallel=self.sim_worker.sc.framework.parallel)
        levels = issue_levels(self.sim_worker.issues)
        if levels['error']:
            print(f"[graph] issues: {levels}")
            return 1
        result = self.sim_worker.run_analysis()
        data = analysis_to_dict(result)
        text = report_text(result)
        dump_yaml(data, outdir / "report.yaml")
        dump_json_path(data, outdir / "report.json")
        (outdir / "report.txt").write_text(text)
        print(text)
        print(f"[graph] issues: {levels}")
        written = [str(outdir / "report.txt")]
        if graph is not None:
            written += ["graph.json", "graph.dot"]
        print(f"[written] {', '.join(written)}")
        return 0

    def write_profile(self) -> int:
        """profile 主流程：算子明细与 analyze 使用同一次阶段计时。"""
        from itertools import islice
        from llmsim.profile import build_profile, export_profile, hotspots

        worker = self.sim_worker
        if issue_levels(worker.issues).get('error', 0):
            print('[profile] 图形状校验失败，请检查 infershape 输出')
            return 1
        path = Path(self.outdir) / 'profile.xlsx'
        path.parent.mkdir(parents=True, exist_ok=True)
        phases = build_profile(worker)
        result = worker.run_analysis(phases)
        export_profile(worker, result, path, phases)
        for p in phases:
            metric = 'TTFT' if p.phase == 'Prefill' else 'TPOT'
            print(f'[profile] {metric} = {p.e2e_ms:.4f} ms (estimated)')
            for row in islice(hotspots([p]), 3):
                precision = row['计费精度'] or row['执行路径']
                print(f"  {row['算子类型']} ({row['Kernel']}, {precision}): "
                      f"{row['阶段占比 %']:.1%} · {row['主要瓶颈']}")
        if not phases:
            print('[profile] 解析式模型无算子图，只导出 E2E 基准')
        print(f'[written] {path}')
        return 0

    def write_graph(self) -> int:
        """infershape 主流程：只 dump graph.json / graph.dot，不做性能估算。

        解析型 profile（BaseArchProfile）没有结构图，此时返回 1 并提示 N/A。
        """
        graph = self.sim_worker.archprofile_obj.graph
        if graph is None:
            print("[base] analytic profile has no structure graph; infershape N/A")
            return 1
        dump_json(graph, Path(self.outdir), self.sim_worker.issues)
        dump_dot(graph, Path(self.outdir))
        return int(bool(issue_levels(self.sim_worker.issues)['error']))
