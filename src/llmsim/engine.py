from __future__ import annotations
from pathlib import Path
from llmsim.worker.worker import SIMWorker
from llmsim.graph.dump import dump_dot, dump_json, write_spec
from llmsim.util.io import report_text, issue_levels, analysis_to_dict, dump_yaml, dump_json as dump_json_path
    
    
class SIMEngine:
    def __init__(self, config, gpu_yaml, cpu_yaml, expand, outdir):
        self.sim_worker = SIMWorker(config, gpu_yaml, cpu_yaml, expand)
        self.outdir = outdir
    
    def write_outputs(self):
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
        print(f"[written] {outdir / 'report.txt'}, graph.json, graph.dot")
        return 0 if levels.get("error", 0) == 0 else 1

    def write_graph(self) -> int:
        graph = self.sim_worker.archprofile_obj.graph
        if graph is None:
            print("[base] analytic profile has no structure graph; infershape N/A")
            return 1
        dump_json(graph, Path(self.outdir), self.sim_worker.issues)
        dump_dot(graph, Path(self.outdir))
        return 0
        
    
        
    
        
    
    
