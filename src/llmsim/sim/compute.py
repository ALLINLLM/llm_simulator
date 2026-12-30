"""部署性能估算：FLOPs → TTFT / TPOT / 吞吐。

从 ArchProfile（graph 驱动或解析公式）取 FLOPs，除以校准后的有效算力，
再叠加通信、CPU 调度、权重流式带宽下限与投机解码加速，得到单次推理的
核心时间指标。硬件与场景校准分别从 SimConfig 的 hardware.calibration 和 calibration 读取。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..backends import GPUSpec, HardwareConfig
from ..model.statistics import request_flops, step_work
from ..model.execution import ExecutionContext
from .calibration import utilization, decode_speedup, cpu_step_seconds
from .pipeline import StageTime, critical_path
from .workload import schedule
from ..config import SimConfig


@dataclass
class ComputeResult:
    """单次推理（1 request prefill + batch decode）的估算结果，时间单位为秒/毫秒。"""

    prefill_flops: int
    decode_flops_per_token: float
    prefill_time_s: float
    decode_step_time_s: float
    throughput_tps: float
    ttft_s: float
    tpot_ms: float
    gpu_bound: bool
    hardware: HardwareConfig
    reasoning_tokens: int = 0
    answer_tokens: int = 0
    think_time_s: float = 0.0
    answer_time_s: float = 0.0
    comm_time_s: float = 0.0
    prefill_input_tokens: int = 0
    decode_input_tokens: int = 0
    prefill_requests: int = 0
    decode_requests: int = 0
    prefill_batch: int = 0
    decode_batch: int = 0
    prefill_batch_flops: int = 0
    prefill_serial_ms: float = 0.0
    pp_overlap_ms: float = 0.0


def compute_estimate(archprofile_obj: "ArchProfile", sc: SimConfig, gpu: GPUSpec,
                     *, phases=None) -> ComputeResult:
    """核心估算入口：prefill/decode FLOPs + 时间指标 + 吞吐 + TTFT/TPOT。

    有算子明细时采用首批的关键路径，否则使用模型级近似。TPOT 是整批同步
    前进一步的延迟；只有吞吐乘活跃序列数，不把延迟除以 batch。
    """
    fw, infer, hardware, calib = sc.framework, sc.infer, sc.hardware, sc.calibration
    util = utilization(sc, gpu)
    tflops = gpu.effective_tflops(fw.quant) * util * 1e12

    prefill_par = fw.parallel_for(prefill=True)
    decode_par = fw.parallel_for(prefill=False)
    archprofile_obj.validate_parallel(archprofile_obj.meta, prefill_par)
    archprofile_obj.validate_parallel(archprofile_obj.meta, decode_par)
    input_tokens, num_req = infer.resolve(fw, prefill=True)
    decode_input, decode_requests = infer.resolve(fw, prefill=False)
    reasoning_tokens = max(fw.sampling.reasoning_tokens, 0)
    system_tokens = max(fw.sampling.system_tokens, 0)
    answer_tokens = infer.output_tokens
    if phases:
        pre, dec = phases
        prefill, decode = pre.steps, dec.steps[0]
    else:
        *prefill, decode = schedule(fw, infer, calib)
    pre_batch, eff_batch = prefill[0].batch, decode.batch
    attention_coef = float(calib.get('attention_coef', 1.0))

    def compute_seconds(work):
        return (work.flops + work.attention_flops * (attention_coef - 1)) / tflops

    if phases:
        prefill_flops, per_tok = pre.work.flops, dec.work.flops / eff_batch
        serial_s = pre.device_ms / 1000
        prefill_time_s, decode_step_time_s = pre.e2e_ms / 1000, dec.e2e_ms / 1000
        gpu_bound = not dec.cpu_wait_ms
        # 链路服务时间去重，但不扣除 PP 重叠；不是墙钟时间。
        comm_prefill, comm_decode = (phase.link_ms / 1000 for phase in phases)
    else:
        bw = hardware.link_bandwidth(gpu)
        gather = float(calib.get('parallel', {}).get('gather_coef', 1.0))

        def communication_seconds(work):
            if not work.wire:
                return 0.0
            if bw <= 0:
                raise ValueError('多卡通信需要正数的互联带宽')
            return (work.wire + work.cp_wire * (gather - 1)) / (bw * 1e9)

        # 无逐算子计时时，对相同的模型工作量做均衡 stage 近似。
        chunks = []
        comm_prefill = prefill_flops = serial_s = 0.0
        for step in prefill:
            work = step_work(archprofile_obj, fw, step)
            prefill_flops += work.flops
            comm = communication_seconds(work)
            comm_prefill += comm
            elapsed = compute_seconds(work) + comm
            serial_s += elapsed
            if (prefill_par.pp_size > 1 and fw.chunked_prefill.enabled
                    and fw.chunked_prefill.pp_overlap):
                boundary = work.pp_wire / (bw * 1e9) if work.pp_wire else 0.0
                local = (elapsed - boundary) / prefill_par.pp_size
                send = boundary / (prefill_par.pp_size - 1)
                chunks.append([StageTime(local, 0, 0, send if i < prefill_par.pp_size - 1 else 0)
                               for i in range(prefill_par.pp_size)])
        prefill_time_s = sum(critical_path(chunks)) if len(chunks) > 1 else serial_s
        work = step_work(archprofile_obj, fw, decode)
        per_tok = work.flops / eff_batch
        comm_decode = communication_seconds(work)
        device = compute_seconds(work) + comm_decode
        if calib.get('decode_weights_bounded', True):
            param_bytes = archprofile_obj.active_weight_bytes(fw.quant, decode_par, decode.pool_batch)
            device = max(device, param_bytes / (gpu.mem_bw_gbps * 1e9))
        host = cpu_step_seconds(hardware.cpu, eff_batch)
        gpu_bound = device >= host
        decode_step_time_s = max(device, host) / decode_speedup(fw, calib)

    total_prefill_flops = int(request_flops(archprofile_obj, fw, prefill, prefill_flops, num_req))
    prefill_flops = int(prefill_flops)
    throughput_tps = min(decode_requests, decode_par.dp_size * eff_batch) / max(decode_step_time_s, 1e-12)
    think_time_s = answer_time_s = 0.0
    if reasoning_tokens:
        # 仅用于展示思考和回答的算力时间分解，不影响实际阶段调度。
        def prefix_seconds(width):
            step = ExecutionContext.create(prefill_par, prefill=True, batch=pre_batch, width=width,
                                           pool_batch=prefill[0].pool_batch)
            return compute_seconds(step_work(archprofile_obj, fw, step))

        think_time_s = prefix_seconds(system_tokens + reasoning_tokens)
        answer_time_s = prefix_seconds(input_tokens + system_tokens + reasoning_tokens) - think_time_s

    return ComputeResult(
        prefill_flops=total_prefill_flops, prefill_batch_flops=prefill_flops,
        decode_flops_per_token=per_tok,
        prefill_time_s=prefill_time_s,
        decode_step_time_s=decode_step_time_s,
        throughput_tps=throughput_tps,
        ttft_s=prefill_time_s,
        tpot_ms=decode_step_time_s * 1000.0,
        prefill_input_tokens=input_tokens, decode_input_tokens=decode_input,
        prefill_requests=num_req, decode_requests=decode_requests,
        prefill_batch=pre_batch, decode_batch=eff_batch,
        prefill_serial_ms=serial_s * 1000, pp_overlap_ms=max(0., serial_s - prefill_time_s) * 1000,
        gpu_bound=gpu_bound,
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
        think_time_s=think_time_s,
        answer_time_s=answer_time_s,
        hardware=hardware,
        comm_time_s=comm_prefill + comm_decode,
    )
