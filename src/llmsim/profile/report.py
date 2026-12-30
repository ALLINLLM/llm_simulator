"""从同一批 OperatorCost 生成算子明细、E2E 拆分和分阶段热点表。"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..model.statistics import ModelWork
from ..model.operators.work import COMM, MATRIX
from ..model.execution import PREFILL
from ..sim.timing import CostModel, PhaseSummary, estimate_phases
from .xlsx import write_workbook


def build_profile(worker) -> list[PhaseSummary]:
    worker._refresh_runtime_models()
    return estimate_phases(worker.sc, worker.gpu, worker.archprofile_obj)


def _details(worker, phases):
    """每个算子生成一行，字典的插入顺序即工作表列顺序。"""
    sc, fw = worker.sc, worker.sc.framework
    b = fw.batch
    for p in phases:
        par = fw.parallel_for(prefill=p.phase == PREFILL)
        capacity = b.max_num_seqs * par.dp_size
        length, requests = sc.infer.resolve(fw, prefill=p.phase == PREFILL)
        common = {
            '模型': worker.meta.architecture,
            '硬件': worker.gpu.name,
            '框架': fw.framework,
            'TP': par.tp_size,
            'Attention TP': par.attention_tp_size,
            'Attention 计算头切分度': par.attention_tp_size if p.phase == PREFILL else par.decode_head_parallel_size,
            'SP': par.sp_size,
            'PP': par.pp_size,
            'DP': par.dp_size,
            'CP': par.pcp_size if p.phase == PREFILL else par.dcp_size,
            'CP 模式': par.cp_mode_for(prefill=p.phase == PREFILL),
            'EP': par.ep_size,
            '总请求数': requests,
            '总并发上限': capacity,
            '有效总并发': min(requests, p.steps[0].batch * fw.dp_size),
            '最大句长': fw.max_model_len or worker.meta.max_position_embeddings,
            '输入长度': length,
            '输出长度': sc.infer.output_tokens,
        }
        stages = p.pp_stages
        for r in p.rows:
            stage = stages.get(r.pp_stage)
            load = r.expert_load
            compute_util, memory_util, link_util = r.efficiencies
            yield {
                **common,
                '阶段': p.phase,
                '算子 SP': r.sp_size,
                '算子名': r.name,
                '算子类型': r.op_type,
                '层': r.layer,
                'Kernel': r.kernel,
                '执行路径': r.path,
                '调用次数': r.calls,
                '批量': r.step.batch,
                '本块全局序长': r.step.width,
                '本地序长': r.step.seq,
                '每卡查询序长': par.local_query_length(r.step.width) if p.phase == PREFILL else 1,
                'KV 长度': r.step.kv,
                '计费精度': r.dtype,
                '输入张量': '; '.join(name for name, _, _ in r.inputs),
                '输入 Shape': '; '.join(str(list(shape)) for _, shape, _ in r.inputs),
                '输入 dtype': '; '.join(dt for _, _, dt in r.inputs),
                '输出张量': '; '.join(name for name, _, _ in r.outputs),
                '输出 Shape': '; '.join(str(list(shape)) for _, shape, _ in r.outputs),
                '输出 dtype': '; '.join(dt for _, _, dt in r.outputs),
                'FLOPs': r.flops,
                'HBM 字节': r.hbm,
                '通信字节': r.wire,
                '峰值 TFLOPS': r.peak,
                'HBM 峰值 GB/s': r.hbm_bw,
                '互联峰值 GB/s': r.link_bw if r.path == COMM else None,
                '计算 ms': r.compute_ms,
                '访存 ms': r.memory_ms,
                '通信 ms': r.link_ms,
                '算子耗时 ms': r.ms,
                '阶段占比 %': r.accounted_ms / p.device_ms if p.device_ms else None,
                '算术强度 FLOP/B': r.intensity,
                '计算利用率 %': compute_util,
                '访存利用率 %': memory_util,
                '互联利用率 %': link_util,
                '瓶颈': r.bound,
                '单次耗时 ms': r.ms / r.calls,
                'PP Stage': r.pp_stage,
                'Stage 内占比 %': r.ms / stage.total_ms if stage and stage.total_ms else None,
                '去重耗时 ms': r.accounted_ms,
                '去重通信字节': r.accounted_wire,
                '备注': r.note,
                '池内 Token 数': load.pool_tokens if load else None,
                '有效专家对': load.effective_pairs if load else None,
                '分配专家对': load.allocated_pairs if load else None,
                '常驻专家槽位': load.resident_experts if load else None,
                '命中路由专家': load.active_routed_experts if load else None,
                '命中共享专家': load.active_shared_experts if load else None,
                '命中专家数': load.active_experts if load else None,
                '专家命中率 %': load.weight_read_ratio if load else None,
                '专家权重读取字节': r.expert_weight_bytes,
            }


def _summary(worker, phases, result):
    fw = worker.sc.framework
    yield True, ('E2E 估算', '阶段口径', '总耗时 ms', 'Matrix Core ms', '非 Matrix Core ms', '通信算子 ms',
                 'CPU 等待 ms', '投机加速比', '串行设备 ms', 'PP 重叠节省 ms')
    for p in phases:
        label = 'TTFT' if p.phase == PREFILL else 'TPOT'
        yield False, (label, p.phase, p.e2e_ms, *(t / p.speedup for t in p.critical_ms),
                      p.cpu_wait_ms / p.speedup, p.speedup, p.device_ms, p.overlap_ms)
    if not phases:
        yield False, ('无算子图', '解析式模型仅提供 analyze 基准，无法拆分或排名。')
    yield False, ('analyze 对照', 'TTFT (ms)', result.compute.ttft_s * 1000, 'TPOT (ms)', result.compute.tpot_ms)
    phase_cards = {
        p.phase: fw.parallel_for(prefill=p.phase == PREFILL).total_cards
        * fw.parallel_for(prefill=p.phase == PREFILL).dp_size
        for p in phases
    }
    yield False, ('模型', worker.cfg['model'], worker.gpu.name,
                  '阶段并行总卡数（含 DP）', phase_cards)
    if phases and any(fw.parallel_for(prefill=p.phase == PREFILL).pp_size > 1 for p in phases):
        yield True, ('PP 本地统计', 'PP Stage（从 0 编号）', '本地总耗时 ms', '通信合计 ms',
                     '其中 send ms', '其中 receive ms')
        for p in phases:
            for index, stage in p.pp_stages.items():
                yield False, (p.phase + ' · PP', index, stage.total_ms, stage.comm_ms,
                              stage.send_ms, stage.receive_ms)
        yield False, ('PP 口径', '各 Stage 均含本端收发与本阶段 CP 通信，不含 CPU 等待和投机加速；请勿跨 Stage 直接相加。')
    for warning in result.warnings:
        yield False, ('警告', warning)
    yield True, ('估算口径', '以下均为模拟结果，不是硬件计数器实测')
    if phases:
        model = CostModel(worker.sc, worker.gpu)
        yield False, ('校准系数', '计算 / HBM / 互联 / 通信启动 μs', model.util, model.mem_util,
                      model.link_util, model.launch_ms * 1000)
    for key, value in [
        ('TTFT', '首批完整提示词，不含排队、网络和客户端耗时。分块 PP 按实际累计 KV 逐块调度；其他同形块按平均 KV 合并。'),
        ('TPOT', '稳态批次一步对应每条序列一个输出 token，不除以批量；拆分各项已除以投机加速比。'),
        ('analyze', '图模型与 profile 使用相同的首批关键路径和稳态步延迟；无图时按模型级估算。'),
        ('计算与访存', '单算子取计算、HBM、互联耗时最大值。TTFT 拆分取 PP 关键路径；阶段占比和热点按去重串行工作量统计。'),
        ('计费精度', '选择估算计算时间所用的硬件峰值档位，不是累加器精度。矩阵按主运算选档，向量按 FP32 等效，通信不适用。'),
        ('输入/输出 dtype', '按张量名称顺序列出运行时数据类型，用于估算字节数。FP8 GEMM 的激活和权重 scale 均按 FP32 计，不改变 FP8 算力档位。'),
        ('统计范围', 'Shape 和 dtype 为单次图输入输出；FLOPs、字节、耗时已乘调用次数。注意力输入已含可见历史 KV，融合核按主路径归类。'),
        ('SP', 'SP 表示配置的最大组宽，算子 SP 表示实际参与数。仅合适的 AllReduce → Norm 改为 ReduceScatter → 局部 Norm → AllGather。'),
        ('CP', '按阶段显示启用的组宽；PCP 分发提示词并汇集 KV，DCP 分片历史 KV 并合并注意力结果。二者独立配置。'),
        ('通信', 'TP 按 ring 流量，EP 按远端激活，CP 按 KV、FFN 和采样边界分别估算。PP 两端均有本地耗时，阶段占比和热点按去重耗时统计。'),
        ('效率', '累计 FLOP 或字节 ÷ (峰值 × 算子时间)；空白表示不适用或未建模，不代表实测为零。'),
    ]:
        yield False, (key, value)


def hotspots(phases):
    """按阶段、细粒度算子类型、内核和精度合并。效率按实际估算耗时加权。"""
    row_number = 2
    for phase in phases:
        groups = defaultdict(list)
        for r in phase.rows:
            # 先按全局路径去重，再合并耗时、字节和利用率；保留工作表原始行号。
            if r.accounted_ms:
                groups[(r.op_type, r.kernel, r.path, r.dtype)].append((row_number, r))
            row_number += 1
        ranked = sorted(groups.items(), key=lambda item: -sum(r.ms for _, r in item[1]))
        cumulative = 0.0
        for rank, (key, group) in enumerate(ranked, 1):
            rows = [r for _, r in group]
            ms = sum(r.ms for r in rows)
            share = ms / phase.device_ms
            cumulative += share
            slow_row, slow = max(group, key=lambda pair: pair[1].ms)
            by_bound = defaultdict(float)
            for r in rows:
                by_bound[r.bound] += r.ms
            bound = max(by_bound, key=by_bound.get)
            work = ModelWork.aggregate(rows)
            flops, hbm, wire = work.flops, work.hbm, work.local_wire
            efficiencies = []
            for i in range(3):
                ideal = sum((r.efficiencies[i] or 0) * r.ms for r in rows)
                efficiencies.append(ideal / ms if ideal else None)
            hint = {'互联': '检查通信分组、消息尺寸与计算重叠',
                    '访存': '检查权重与 KV 复用、量化或算子融合',
                    '计算': '检查矩阵分块、计算精度及批量' if slow.path == MATRIX else '检查向量化和逐元素融合'}[bound]
            op_type, kernel, path, dtype = key
            compute_eff, memory_eff, link_eff = efficiencies
            yield {
                '阶段': phase.phase,
                '排名': rank,
                '算子类型': op_type,
                'Kernel': kernel,
                '执行路径': path,
                '计费精度': dtype,
                '调用次数': work.calls,
                '总耗时 ms': ms,
                '阶段占比 %': share,
                '累计占比 %': min(cumulative, 1.0),
                '主要瓶颈': bound,
                '计算效率 %': compute_eff,
                '访存效率 %': memory_eff,
                '互联效率 %': link_eff,
                'FLOPs': flops,
                'HBM 字节': hbm,
                '通信字节': wire,
                '平均 TFLOPS': flops / ms / 1e9 if flops else None,
                '平均访存 GB/s': hbm / ms / 1e6 if hbm else None,
                '算术强度 FLOP/B': work.intensity,
                '最慢实例': slow.name,
                '明细行号': slow_row,
                '排查建议': hint,
            }


def _summary_rows(worker, phases, result):
    """把 E2E、校准和统计口径放入独立的可筛选汇总表。"""
    titles = ['项目', '说明', *[f'值{i}' for i in range(1, 9)]]
    for _, values in _summary(worker, phases, result):
        values = list(values)
        padded = values + [None] * (len(titles) - len(values))
        yield dict(zip(titles, padded[:len(titles)], strict=True))


def export_profile(worker, result, path: Path, phases=None) -> list[PhaseSummary]:
    if phases is None:
        phases = build_profile(worker)
    write_workbook(path, [
        ('算子明细', _details(worker, phases), []),
        ('热点分析', hotspots(phases), []),
        ('统计汇总', _summary_rows(worker, phases, result), []),
    ])
    return phases
