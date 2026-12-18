"""SIMEngine：编排层入口，串起配置装载 → 分析 → 报告/图输出。

上层只与 SIMEngine 打交道：analyze 走 write_outputs（完整报告 + 计算图），
infershape 走 write_graph（只 dump 图，不做性能分析）。
"""
from __future__ import annotations
from pathlib import Path
from llmsim.worker.worker import SIMWorker
from llmsim.graph.dump import dump_dot, dump_json, write_spec
from llmsim.util.io import report_text, issue_levels, analysis_to_dict, dump_yaml, dump_json as dump_json_path
    
    
class SIMEngine:
    """分析编排器：持有 SIMWorker（profile/估算）与输出目录。

    真正的建模工作都在 SIMWorker 里完成，本类只负责产物落盘与返回码。
    """

    def __init__(self, config, gpu_yaml, cpu_yaml, expand, outdir):
        self.sim_worker = SIMWorker(config, gpu_yaml, cpu_yaml, expand)
        self.outdir = outdir

    def write_outputs(self):
        """analyze 主流程：跑完整分析并落盘全部产物。

        返回码语义：issues 中无 error 级返回 0，否则返回 1（供 CLI 透传）。
        """
        result = self.sim_worker.run_analysis()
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
        dump_yaml(analysis_to_dict(result), outdir / "report.yaml")
        dump_json_path(analysis_to_dict(result), outdir / "report.json")
        (outdir / "report.txt").write_text(report_text(result))
        levels = issue_levels(self.sim_worker.issues)
        print(report_text(result))
        print(f"[graph] issues: {levels}")
        written = [str(outdir / "report.txt")]
        if graph is not None:
            written += ["graph.json", "graph.dot"]
        print(f"[written] {', '.join(written)}")
        return 0 if levels.get("error", 0) == 0 else 1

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
        return 0
        
    
        
    
        
    
    
