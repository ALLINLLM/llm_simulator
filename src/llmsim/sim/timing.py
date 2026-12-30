"""按计算图逐算子估算单副本推理路径；时间单位 ms，流量单位 byte。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

from ..model.statistics import execution_stats
from ..model.operators.work import COMM, MATRIX, VECTOR, OperatorWork
from ..model.statistics import ModelWork
from .calibration import cpu_step_seconds, decode_speedup, utilization
from .pipeline import StageTime, critical_path
from ..model.execution import DECODE, PREFILL, ExecutionContext
from .workload import schedule


@dataclass(frozen=True)
class OperatorCost(OperatorWork):
    """模型工作量的计时视图；dtype 为硬件实际采用的峰值档位。"""
    step: ExecutionContext
    peak: float | None
    hbm_bw: float
    link_bw: float
    compute_ms: float
    memory_ms: float
    link_ms: float

    @property
    def ms(self):
        """本 stage 的算子耗时，包括本端等待链路完成的时间。"""
        return max(self.compute_ms, self.memory_ms, self.link_ms)

    @property
    def accounted_ms(self):
        """整条路径上的新增时间；已匹配的接收端与发送端共用一次传输。"""
        return 0.0 if self.paired_send is not None else self.ms

    @property
    def bound(self):
        if not self.ms:
            return '无独立耗时'
        if self.ms == self.link_ms:
            return '互联'
        return '访存' if self.ms == self.memory_ms else '计算'

    @property
    def efficiencies(self):
        # 实际完成量 / (算子时间 × 理论峰值)，不能把校准参数直接当作利用率。
        return (self.flops / (self.ms * self.peak * 1e9) if self.ms and self.peak and self.flops else None,
                self.hbm / (self.ms * self.hbm_bw * 1e6) if self.ms and self.hbm else None,
                self.wire / (self.ms * self.link_bw * 1e6) if self.ms and self.wire else None)


def _compute_dtype(dtype, gpu):
    """将模型声明的执行精度映射到设备档位，不修改实际张量。"""
    if dtype.startswith('fp8'):
        dtype = 'fp8'
    if dtype == 'fp4' and gpu.tflops_fp4 is None:
        # 混合精度模型可有 FP4 存储的专家，即使执行卡不支持原生 FP4。
        return 'bf16', 'FP4 存储，按 BF16 解量化计算；不含转换开销'
    if dtype not in ('bf16', 'fp16', 'fp8', 'fp4', 'int8', 'int4'):
        return 'bf16', f'{dtype} 缺少矩阵峰值，按 BF16 近似'
    return dtype, ''


class CostModel:
    def __init__(self, sc, gpu):
        self.fw, self.gpu = sc.framework, gpu
        device, calib = sc.hardware.calibration, sc.calibration
        self.util = utilization(sc, gpu)
        self.mem_util = device.hbm_utilization
        self.link_util = device.link_utilization
        self.launch_ms = device.link_latency_us / 1000
        self.coef = float(calib.get('attention_coef', 1.0))
        self.gather = float(calib.get('parallel', {}).get('gather_coef', 1.0))
        self.bw = sc.hardware.link_bandwidth(gpu)
        self.vector = float(gpu.extra.get('tflops_vector', gpu.tflops_bf16 / 16))
        if not all(isfinite(v) and v > 0 for v in (gpu.mem_bw_gbps, self.vector, gpu.tflops_bf16)):
            raise ValueError('profile 需要正数的 GPU 算力和显存带宽')
        if not all(isfinite(v) and v >= 0 for v in (self.coef, self.gather)):
            raise ValueError('profile 校准系数必须为非负有限值')

    def operators(self, phase_model, step):
        """只给不可变的模型工作量计时，不创建阶段模型。"""
        for work in execution_stats(phase_model, step, self.fw):
            note, peak, dtype = work.note, None, ''
            if work.path == MATRIX:
                dtype, note = _compute_dtype(work.dtype, self.gpu)
                peak = self.gpu.effective_tflops(dtype)
            elif work.path == VECTOR:
                dtype, peak = 'FP32 等效', self.vector
                if 'tflops_vector' not in self.gpu.extra:
                    note = '向量峰值用 BF16 矩阵峰值 / 16 代理'
            if work.wire and (not isfinite(self.bw) or self.bw <= 0):
                raise ValueError('多卡通信需要正数的互联带宽')
            if peak is not None and (not isfinite(peak) or peak <= 0):
                raise ValueError(f'{work.name} 的峰值算力必须为正数')
            comp = work.flops / (peak * self.util * 1e9) if peak else 0
            if work.attention_work:
                comp *= self.coef
            mem = work.hbm / (self.gpu.mem_bw_gbps * self.mem_util * 1e6)
            link = 0.0
            if work.wire:
                factor = self.gather if work.context_parallel else 1.0
                link = work.calls * self.launch_ms + work.wire * factor / (self.bw * self.link_util * 1e6)
            yield OperatorCost(**dict(vars(work), dtype=dtype, note=note), step=step, peak=peak,
                               hbm_bw=self.gpu.mem_bw_gbps, link_bw=self.bw, compute_ms=comp,
                               memory_ms=mem, link_ms=link)


@dataclass
class StageSummary:
    """PP 单个 stage 的本地耗时，收发都参与统计，不能跨 stage 直接求和。"""
    total_ms: float = 0.0
    comm_ms: float = 0.0
    send_ms: float = 0.0
    receive_ms: float = 0.0


@dataclass(frozen=True)
class PhaseSummary:
    phase: str
    rows: list[OperatorCost]
    steps: tuple[ExecutionContext, ...]
    matrix_ms: float
    vector_ms: float
    comm_ms: float
    cpu_wait_ms: float
    speedup: float
    work: ModelWork
    pipeline_ms: tuple[float, float, float] | None = None

    @property
    def critical_ms(self):
        return self.pipeline_ms or (self.matrix_ms, self.vector_ms, self.comm_ms)

    @property
    def overlap_ms(self):
        return max(0.0, self.device_ms - sum(self.critical_ms))

    @property
    def pp_stages(self) -> dict[int, StageSummary]:
        stages = defaultdict(StageSummary)
        for row in self.rows:
            stage = stages[row.pp_stage]
            stage.total_ms += row.ms
            if row.path == COMM:
                stage.comm_ms += row.ms
            if row.pipeline_role == 'send':
                stage.send_ms += row.ms
            elif row.pipeline_role == 'receive':
                stage.receive_ms += row.ms
        return dict(stages)

    @property
    def link_ms(self):
        return sum(r.link_ms for r in self.rows if r.paired_send is None)

    @property
    def device_ms(self):
        return self.matrix_ms + self.vector_ms + self.comm_ms

    @property
    def e2e_ms(self):
        return (sum(self.critical_ms) + self.cpu_wait_ms) / self.speedup


def _stage_times(rows, pp):
    times = [[0.] * 4 for _ in range(pp)]
    path_index = {MATRIX: 0, VECTOR: 1, COMM: 2}
    for r in rows:
        index = 3 if r.pipeline_role == 'send' else path_index[r.path]
        times[r.pp_stage][index] += r.accounted_ms
    return [StageTime(*t) for t in times]


def estimate_phases(sc, gpu, arch) -> list[PhaseSummary]:
    """使用 Worker 已构建的阶段模型生成 Prefill/Decode 计时结果。"""
    phase_models = getattr(arch, 'phase_models', None)
    if phase_models is None:
        graph = arch
        if graph is None:
            return []
        phase_models = {PREFILL: graph, DECODE: graph}
    elif not any(phase_model.graph is not None for phase_model in phase_models.values()):
        return []
    model = CostModel(sc, gpu)
    calib = sc.calibration
    steps = schedule(sc.framework, sc.infer, calib)
    phases = []
    fw = sc.framework
    for phase in (PREFILL, DECODE):
        rows, chunks = [], []
        current = tuple(s for s in steps if s.phase == phase)
        phase_model = phase_models[phase]
        for step in current:
            block = list(model.operators(phase_model, step))
            rows.extend(block)
            if (phase == PREFILL and fw.pp_size > 1 and fw.chunked_prefill.enabled
                    and fw.chunked_prefill.pp_overlap):
                chunks.append(_stage_times(block, fw.pp_size))
        times = [sum(r.accounted_ms for r in rows if r.path == path) for path in (MATRIX, VECTOR, COMM)]
        wait, speedup = 0.0, 1.0
        if phase == DECODE:
            cpu_ms = cpu_step_seconds(sc.hardware.cpu, current[0].batch) * 1000
            wait = max(0.0, cpu_ms - sum(times))
            speedup = decode_speedup(fw, calib)
        path = critical_path(chunks) if len(chunks) > 1 else None
        phases.append(PhaseSummary(phase, rows, current, *times, wait, speedup, ModelWork.aggregate(rows), path))
    return phases
