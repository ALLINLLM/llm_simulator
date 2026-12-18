"""SIMWorker：把配置、模型元数据、硬件规格装配成可估算的 profile。

构建顺序即依赖顺序：yaml 配置 → SimConfig → 模型解析（本地/HF/ModelScope，
只取 config.json）→ quant 决策 → GPU 后端 → 计算图 + infershape → 校准系数。
run_analysis 在此之上调用 compute_memory / compute_estimate 得出最终结果。
"""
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
    """单次分析的装配与执行单元：profile 构建 + compute/memory 调用。

    所有建模输入在 __init__ 一次性装配完毕（config / 模型 meta / GPU /
    图与 infershape issues / 校准系数），run_analysis 只做纯估算。
    """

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
        """yaml dict → SimConfig；命令行 --gpu-yaml/--cpu-yaml 优先级高于配置文件。"""
        sc = sim_config_from_dict(self.cfg)
        if self.gpu_yaml:
            sc.gpu_yaml = self.gpu_yaml
        if self.cpu_yaml:
            sc.cpu = load_cpu_overhead(self.cpu_yaml)
        return sc

    def build_and_infer(self):
        """按 model_type 路由到具体 ArchProfile 并做形状推断。

        返回 (profile, issues)：issues 是 infershape 的结构核查结果，
        引擎据此决定返回码。解析型 profile 无图，issues 恒为空。
        """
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
        """完整估算：先算显存（compute_memory），再以其结果为输入算计算耗时。

        compute_estimate 需要 mem= 参数——显存拆分（TP/PP 切几份、放不放得下）
        决定了单卡视角的 FLOPs/带宽折算，因此必须先 memory 后 compute。
        显存超单卡只作为 warning 记录，不中断分析。
        """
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
