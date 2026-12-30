"""SIMEngine：编排层入口，串起配置装载 → 阶段模型消费 → 阶段产物输出。

上层只与 SIMEngine 打交道：analyze 将汇总报告打印到终端，并只在 Prefill/Decode
目录保存各自的图、模型快照和 report；infershape 走 write_graph（只 dump Prefill 图，
不做性能分析）。阶段模型由 SIMWorker 在初始化时创建，本模块不再负责构建阶段图。
"""
from __future__ import annotations
from pathlib import Path
from llmsim.worker.worker import SIMWorker
from llmsim.graph.dump import dump_dot, dump_json, graph_to_dict, write_spec
from llmsim.model.execution import DECODE, PREFILL
from llmsim.report import report_text, issue_levels
from llmsim.sim.timing import estimate_phases
from llmsim.util import dataclass_dict, dump_yaml, dump_json as dump_json_path


class SIMEngine:
    """分析编排器：持有 SIMWorker（profile/估算）与输出目录。

    Worker 装配上下文，模型和模拟层完成估算；本类只负责阶段快照落盘、终端输出与返回码。
    """

    def __init__(self, config, gpu_yaml, cpu_yaml, expand, outdir):
        self.sim_worker = SIMWorker(config, gpu_yaml, cpu_yaml, expand)
        self.outdir = outdir

    def _write_phase_outputs(self, outdir, phase_model):
        """只导出阶段图和模型快照，不生成 analyze 报告文件。"""
        phase_dir = outdir / phase_model.phase.lower()
        phase_dir.mkdir(parents=True, exist_ok=True)
        graph = phase_model.graph
        dump_json(graph, phase_dir, [])
        dump_dot(graph, phase_dir)
        write_spec(phase_dir, graph,
                   hardware=self.sim_worker.sc.hardware,
                   sampling=self.sim_worker.sc.framework.sampling,
                   parallel=graph.spec.parallel)
        return phase_dir

    @staticmethod
    def _phase_report(phase, graph_data):
        """把单阶段 PhaseSummary 转成独立 report 文件的稳定结构。"""
        timing = {
            'device_ms': phase.device_ms,
            'e2e_ms': phase.e2e_ms,
            'matrix_ms': phase.matrix_ms,
            'vector_ms': phase.vector_ms,
            'comm_ms': phase.comm_ms,
            'cpu_wait_ms': phase.cpu_wait_ms,
            'speedup': phase.speedup,
            'overlap_ms': phase.overlap_ms,
        }
        return {
            'phase': phase.phase,
            'execution': dataclass_dict(phase.steps[0]) if phase.steps else {},
            'timing': timing,
            'work': dataclass_dict(phase.work),
            'operator_rows': len(phase.rows),
            'graph_phase': graph_data.get('phase'),
        }

    @staticmethod
    def _phase_text(report):
        t = report['timing']
        return '\\n'.join([
            '=' * 60,
            f"llmsim phase report — {report['phase']}",
            '=' * 60,
            f"execution: {report['execution']}",
            f"device time : {t['device_ms']:.6f} ms",
            f"E2E time    : {t['e2e_ms']:.6f} ms",
            f"matrix      : {t['matrix_ms']:.6f} ms",
            f"vector      : {t['vector_ms']:.6f} ms",
            f"communication: {t['comm_ms']:.6f} ms",
            f"CPU wait    : {t['cpu_wait_ms']:.6f} ms",
            f"speedup     : {t['speedup']:.6f}",
            f"PP overlap  : {t['overlap_ms']:.6f} ms",
        ]) + '\\n'

    def _write_phase_outputs(self, outdir, phase_model, summary):
        """导出阶段图、模型快照和阶段报告；不写根目录报告。"""
        phase_dir = outdir / phase_model.phase.lower()
        phase_dir.mkdir(parents=True, exist_ok=True)
        graph = phase_model.graph
        graph_data = graph_to_dict(graph, [])
        dump_json(graph, phase_dir, [])
        dump_dot(graph, phase_dir)
        write_spec(phase_dir, graph,
                   hardware=self.sim_worker.sc.hardware,
                   sampling=self.sim_worker.sc.framework.sampling,
                   parallel=graph.spec.parallel)
        report = self._phase_report(summary, graph_data)
        dump_yaml(report, phase_dir / 'report.yaml')
        dump_json_path(report, phase_dir / 'report.json')
        (phase_dir / 'report.txt').write_text(self._phase_text(report))
        return phase_dir

    def write_outputs(self):
        """analyze 主流程：消费 Worker 已构建的阶段模型并落盘产物。"""
        self.sim_worker._refresh_runtime_models()
        outdir = Path(self.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        arch = self.sim_worker.archprofile_obj
        phase_models = arch.phase_models
        prefill_model = phase_models[PREFILL]
        decode_model = phase_models[DECODE]
        graph = prefill_model.graph
        levels = issue_levels(self.sim_worker.issues)
        if levels['error']:
            print(f"[graph] issues: {levels}")
            return 1

        phases = estimate_phases(self.sim_worker.sc, self.sim_worker.gpu, arch)
        result = self.sim_worker.run_analysis(phases if graph is not None else None)
        if graph is not None:
            # analyze 只在阶段目录保存各自图、模型快照和报告，不写根目录报告。
            summaries = {phase.phase: phase for phase in phases}
            for phase_model in (prefill_model, decode_model):
                self._write_phase_outputs(
                    outdir,
                    phase_model,
                    summaries[phase_model.phase],
                )
        text = report_text(result)
        print(text)
        print(f"[graph] issues: {levels}")
        written = ["prefill/", "decode/"] if graph is not None else []
        print(f"[written] {', '.join(written) if written else 'none'}")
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
        self.sim_worker._refresh_runtime_models()
        phase_model = self.sim_worker.archprofile_obj.phase_models[PREFILL]
        graph = phase_model.graph
        if graph is None:
            print("[base] analytic profile has no structure graph; infershape N/A")
            return 1
        dump_json(graph, Path(self.outdir), phase_model.issues)
        dump_dot(graph, Path(self.outdir))
        return int(bool(issue_levels(self.sim_worker.issues)['error']))
