"""SIMWorker：把配置、模型元数据、硬件规格装配成可估算的 profile。

构建顺序即依赖顺序：yaml 配置 → SimConfig（含硬件和策略校准） → 模型解析（本地/HF/ModelScope，
只取 config.json）→ quant 决策 → GPU 后端 → 计算图 + infershape。
run_analysis 将已装配的场景交给 sim.analysis，不依赖报表。
"""
from __future__ import annotations

from llmsim.backends import get_gpu
from llmsim.config import sim_config_from_dict
from llmsim.sim.workload import schedule
from llmsim.model.models.base import create_archprofile_obj
from llmsim.model.metadata import load_meta, resolve_model
from llmsim.sim.analysis import AnalysisResult, analyze
from llmsim.util import load_yaml


class SIMWorker:
    """单次分析的装配与执行单元：profile 构建 + compute/memory 调用。

    所有建模输入在 __init__ 一次性装配完毕（config / 模型 meta / GPU /
    图与 infershape issues / 校准系数），run_analysis 只做纯估算。
    """

    def __init__(self, config, gpu_yaml, cpu_yaml, expand):
        self.config = config
        self.expand = expand
        self.cfg = load_yaml(self.config)
        self.sc = sim_config_from_dict(self.cfg, gpu_yaml=gpu_yaml, cpu_yaml=cpu_yaml)
        resolved = resolve_model(self.cfg["model"], sources=("local", "huggingface", "modelscope"))
        self.meta = load_meta(resolved)

        if not self.sc.framework.quant_explicit:
            self.sc.framework.quant = self.meta.quant.method
        hw = self.sc.hardware
        self.gpu = get_gpu(hw.backend, yaml_path=hw.gpu_yaml)
        self.archprofile_obj, self.issues = self.build_and_infer()

    def build_and_infer(self):
        """按 model_type 路由到具体 ArchProfile 并做形状推断。

        返回 (profile, issues)：issues 是 infershape 的结构核查结果，
        引擎据此决定返回码。解析型 profile 无图，issues 恒为空。
        """
        archprofile_obj = create_archprofile_obj(self.meta, framework_config=self.sc.framework, expand=self.expand)
        issues = archprofile_obj.prepare(schedule(self.sc.framework, self.sc.infer, self.sc.calibration)[0])
        return archprofile_obj, issues

    def run_analysis(self, phases=None) -> AnalysisResult:
        """装配完毕后交给模拟层；可复用同一组已计时阶段。"""
        return analyze(self.archprofile_obj, self.sc, self.gpu, phases=phases)
