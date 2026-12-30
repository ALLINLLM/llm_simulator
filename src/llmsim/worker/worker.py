"""SIMWorker：把配置、模型元数据、硬件规格装配成可估算的 profile。

构建顺序即依赖顺序：yaml 配置 → SimConfig（含硬件和策略校准） → 模型解析（本地/HF/ModelScope，
只取 config.json）→ quant 决策 → GPU 后端 → Prefill/Decode 阶段模型 + infershape。
run_analysis 将已装配的场景交给 sim.analysis，不依赖报表。
"""
from __future__ import annotations

from llmsim.backends import get_gpu
from llmsim.config import sim_config_from_dict
from llmsim.sim.workload import schedule
from llmsim.model.execution import DECODE, PREFILL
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
        self.steps = tuple(schedule(
            self.sc.framework,
            self.sc.infer,
            self.sc.calibration,
        ))
        self.phase_steps = {
            PREFILL: tuple(step for step in self.steps if step.phase == PREFILL),
            DECODE: tuple(step for step in self.steps if step.phase == DECODE),
        }
        self.archprofile_obj, self.issues = self.build_and_infer()
        self._parallel_snapshot = self._parallel_configs()

    def _parallel_configs(self):
        fw = self.sc.framework
        return (fw.parallel_for(prefill=True), fw.parallel_for(prefill=False))

    def _refresh_runtime_models(self):
        """配置对象被调整后，在 Worker 内刷新执行计划并按需重建阶段模型。"""
        current = self._parallel_configs()
        steps = tuple(schedule(
            self.sc.framework,
            self.sc.infer,
            self.sc.calibration,
        ))
        self.steps = steps
        self.phase_steps = {
            PREFILL: tuple(step for step in steps if step.phase == PREFILL),
            DECODE: tuple(step for step in steps if step.phase == DECODE),
        }
        if current == self._parallel_snapshot:
            return
        self.archprofile_obj, self.issues = self.build_and_infer()
        self._parallel_snapshot = current

    def build_and_infer(self):
        """在 Worker 初始化时创建并校验 Prefill/Decode 阶段模型。

        阶段拓扑由 ArchProfile 构建；这里仅把首个真实执行上下文绑定到
        对应阶段模型，得到导出所需的初始 shape 和结构 issues。
        """
        archprofile_obj = create_archprofile_obj(
            self.meta,
            framework_config=self.sc.framework,
            expand=self.expand,
        )
        issues = []
        for phase in (PREFILL, DECODE):
            steps = self.phase_steps[phase]
            if steps and archprofile_obj.phase_model(phase).graph is not None:
                issues.extend(archprofile_obj.phase_model(phase).prepare(steps[0]))
        return archprofile_obj, issues

    def run_analysis(self, phases=None) -> AnalysisResult:
        """装配完毕后交给模拟层；可复用同一组已计时阶段。"""
        self._refresh_runtime_models()
        return analyze(self.archprofile_obj, self.sc, self.gpu, phases=phases)
