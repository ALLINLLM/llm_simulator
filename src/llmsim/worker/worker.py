from __future__ import annotations

from llmsim.backends import get_gpu, load_cpu_overhead
from llmsim.config.config import SimConfig, sim_config_from_dict
from llmsim.graph.infershape import infer_shapes
from llmsim.model.models.base import create_archprofile_obj
from llmsim.model.resolver import load_meta, resolve_model
from llmsim.sim.compute import compute_estimate
from llmsim.sim.memory import compute_memory, load_calibration
from llmsim.util.io import load_yaml, AnalysisResult
import logging, sys

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler(sys.stdout)   # 输出到 stdout
    h.setLevel(logging.INFO)
    h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(h)
    logger.propagate = False  # 可选：避免重复输出


class SIMWorker:
    def __init__(self, config, gpu_yaml, cpu_yaml, expand):
        self.config = config
        self.gpu_yaml = gpu_yaml
        self.cpu_yaml = cpu_yaml
        self.expand = expand
        self.cfg = load_yaml(self.config)
        self.sc = self.sim_from_cfg()
        resolved = resolve_model(self.cfg["model"], sources=("local", "huggingface", "modelscope"))
        self.meta = load_meta(resolved)

        if not self.sc.framework.quant_explicit:
            self.sc.framework.quant = self.meta.quant.method
        self.gpu = get_gpu(self.sc.backend_name, yaml_path=self.sc.gpu_yaml)

        self.archprofile_obj, self.issues = self.build_and_infer()

        self.calib = load_calibration(self.sc.calib_yaml)

    def sim_from_cfg(self) -> "SimConfig":
        sc = sim_config_from_dict(self.cfg)
        if self.gpu_yaml:
            sc.gpu_yaml = self.gpu_yaml
        if self.cpu_yaml:
            sc.cpu = load_cpu_overhead(self.cpu_yaml)
        return sc

    def build_and_infer(self):
        archprofile_obj = create_archprofile_obj(self.meta, framework_config=self.sc.framework, expand=self.expand)
        if getattr(archprofile_obj, "graph", None) is None:
            # R28：BaseArchProfile 不做结构搭建，无 infershape
            logger.info("[base] analytic profile: skip graph build/infershape")
            return archprofile_obj, []
        issues = infer_shapes(archprofile_obj.graph, batch=2, seq=self.sc.infer.input_tokens)
        logger.info(f"*"*60)
        logger.info(f"issues:{issues}")
        logger.info(f"*"*60)
        return archprofile_obj, issues

    def run_analysis(self) -> AnalysisResult:
        memory = compute_memory(self.archprofile_obj, self.meta, self.sc.framework,
                                self.gpu, self.calib)
        compute = compute_estimate(self.archprofile_obj, self.meta, self.sc.framework,
                                   self.gpu, self.sc.cpu, self.sc.infer, self.calib,
                                   mem=memory, hardware=self.sc.hardware)
        warnings: list[str] = []
        if not memory.fits_single:
            warnings.append(f"memory {memory.total_gb:.1f}GB > card "
                            f"{memory.vram_per_card_gb:.1f}GB; "
                            f"need >= {memory.cards_needed} cards")
        return AnalysisResult(meta=self.meta, archprofile_obj=self.archprofile_obj,
                              gpu=self.gpu, fw=self.sc.framework, memory=memory,
                              compute=compute, warnings=warnings)
