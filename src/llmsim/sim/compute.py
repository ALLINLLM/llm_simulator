"""部署性能估算：FLOPs → TTFT / TPOT / 吞吐。

从 ArchProfile（graph 驱动或解析公式）取 FLOPs，除以校准后的有效算力，
再叠加通信、CPU 调度、权重流式带宽下限与投机解码加速，得到单次推理的
核心时间指标。所有可调系数来自 calibration.yaml（load_calibration）。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..backends import CpuOverheadSpec, GPUSpec
from ..graph.infershape import compute_flops_graph, graph_flops_by_kind, infer_shapes
from ..model.metadata import DTYPE_BYTES, ModelMeta
from .memory import load_calibration
from ..config.config import FrameworkConfig, InferConfig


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
    reasoning_tokens: int = 0
    answer_tokens: int = 0
    think_time_s: float = 0.0
    answer_time_s: float = 0.0
    hardware: object = None
    comm_time_s: float = 0.0


def _utilization(fw: FrameworkConfig, gpu: GPUSpec, calib: dict) -> float:
    """有效算力利用率（标称 TFLOPS 的折扣），覆盖粒度逐级变细。

    优先级：per_backend（具体 GPU 型号）> per_framework（vLLM/sglang 调度差异）
    > default；PP 流水线存在 bubble，再乘 util_penalty。
    """
    util = calib.get("utilization", {})
    base = float(util.get("default", 0.45))
    base = float(util.get("per_framework", {}).get(fw.framework, base))
    base = float(util.get("per_backend", {}).get(gpu.name, base))
    if fw.parallel.pp_size > 1:
        base *= float(calib.get("pp", {}).get("util_penalty", 0.9))
    return base


def _bw(meta, fw, gpu, hardware) -> float:
    """互连带宽 GB/s：显式 hardware 覆盖优先，否则用 GPU 预设值。"""
    if hardware is not None and hardware.interconnect_bw_gbps > 0:
        return hardware.interconnect_bw_gbps
    return gpu.interconnect_bw_gbps


def _comm_seconds(meta, fw, gpu, hardware, calib, tokens: int) -> float:
    """CP 切分后的 all-gather 通信时间；未启用 CP（或 mode=none）时为 0。

    每卡收集其余 cp_size-1 份激活：字节数 = gather_coef × tokens × hidden × dtype，
    其中 (div-1)/div 是 ring all-gather 的实际传输量（自己那份不用发）。
    """
    par = fw.parallel
    if par.cp_size > 1 and par.cp_mode in ("dcp", "pcp"):
        div = par.cp_size
    else:
        return 0.0
    coef = float(calib.get("parallel", {}).get("gather_coef", 2.0))
    b = max(int(tokens), 1) * meta.hidden_size * DTYPE_BYTES.get(fw.quant, 2.0)
    comm_bytes = coef * b * (div - 1) / div
    bw = _bw(meta, fw, gpu, hardware)
    return comm_bytes / (bw * 1e9) if bw > 0 else 0.0


def _graph_flops(graph: "Graph", tokens: int, kv_len: int | None = None,
                 tp: int = 1, ep: int = 1, calib: dict | None = None) -> float:
    """graph 驱动单 request 单卡 FLOPs（req 17 / Task 5）。

    build_graph(meta, tp_size=tp, expand=False) → infer_shapes（fresh 图）→
    compute_flops_graph(tp=, ep=)（内部已完成 ÷tp/÷ep，调用方不再除）。
    attention_coef 校准仅作用于 attention 部分。
    """
    calib = calib or {}
    infer_shapes(graph, batch=1, seq=max(int(tokens or 1), 1))
    a_coef = float(calib.get("attention_coef", 1.0))
    total = compute_flops_graph(graph, tokens=tokens, kv_len=kv_len, tp=tp, ep=ep)
    attn = graph_flops_by_kind(graph, tokens=tokens, kv_len=kv_len,
                               tp=tp, ep=ep).get("attention", 0.0)
    return float(total - attn + a_coef * attn)


def _profile_flops(prof: "ArchProfile", tokens: int, kv_len: int | None,
                   tp: int = 1, ep: int = 1, calib: dict | None = None) -> float:
    """R28：有 graph 走图驱动；BaseArchProfile（graph=None）走参数化解析。"""
    graph = getattr(prof, "graph", None)
    if graph is None:
        a_coef = float((calib or {}).get("attention_coef", 1.0))
        return float(prof.estimate_flops(tokens, kv_len=kv_len, tp=tp, ep=ep,
                                         attention_coef=a_coef))
    return _graph_flops(graph, tokens, kv_len, tp, ep, calib)


def _flops_prefill(prof: "ArchProfile", input_tokens: int, num_requests: int, calib: dict,
                   tp: int = 1, ep: int = 1) -> int:
    """prefill：单 request 每 GPU * request 数。"""
    per_req = _profile_flops(prof, max(int(input_tokens), 1), None, max(tp, 1), max(ep, 1), calib)
    return int(per_req * max(int(num_requests), 1))


def _flops_decode_token(prof: "ArchProfile", calib: dict, tp: int = 1, kv_len: int = 1,
                        ep: int = 1) -> float:
    """decode 每 token：单 token 每 request 每 GPU。"""
    return _profile_flops(prof, 1, max(kv_len, 1), max(tp, 1), max(ep, 1), calib)


def compute_estimate(archprofile_obj: "ArchProfile", meta: ModelMeta, fw: FrameworkConfig, gpu: GPUSpec,
                     cpu: CpuOverheadSpec, infer: InferConfig, calib: dict | None = None,
                     mem=None, hardware=None) -> ComputeResult:
    """核心估算入口：prefill/decode FLOPs + 时间指标 + 吞吐 + TTFT/TPOT。

    时间 = FLOPs / 有效算力（utilization 校准后），decode 取 GPU 与 CPU 开销的
    max（batch 内所有请求同步步进，慢的一方决定步时）；TPOT 按 eff_batch 摊到
    每 request。吞吐按 DP replica 数线性扩展。
    """
    calib = calib or load_calibration()
    if hardware is None:
        hardware = getattr(fw, "hardware", None)
    util = _utilization(fw, gpu, calib)
    tflops = gpu.effective_tflops(fw.quant) * util * 1e12

    par = fw.parallel
    dp = max(par.dp_size, 1)
    cp = max(par.cp_size, 1)
    ep = max(par.ep_size, 1)

    num_req = fw.batch.num_requests
    input_tokens = infer.input_tokens
    output_tokens = infer.output_tokens

    smp = fw.sampling
    reasoning_tokens = max(int(getattr(smp, "reasoning_tokens", 0)), 0)
    system_tokens = max(int(getattr(smp, "system_tokens", 0)), 0)
    answer_tokens = output_tokens
    # 思考 token 计入 prefill 负载：建模上视作"提交给引擎一次性算完的前缀"，
    # 输出阶段只拆出可见答案部分的时间
    prefill_input = input_tokens + system_tokens + reasoning_tokens

    eff_input = prefill_input
    if fw.prefix_caching.enabled:
        # 命中的前缀不重算，命中比例 × save_ratio（缓存命中也仍有少量开销）
        save = float(calib.get("prefix_caching", {}).get("save_ratio", 0.9))
        eff_input = max(1, int(prefill_input * (1 - fw.prefix_caching.prefix_hit_ratio * save)))

    num_req_replicas = max(1, -(-num_req // dp))  # ceil per-replica request subset
    eff_batch = min(num_req_replicas, fw.batch.max_num_seqs) or 1

    prefill_flops = _flops_prefill(archprofile_obj, eff_input, num_req_replicas, calib,
                                   tp=par.tp_size, ep=ep)
    if par.cp_mode in ("dcp", "pcp"):
        prefill_flops = int(prefill_flops / cp)

    kv_base = input_tokens + system_tokens
    # decode 用平均 KV 长度（摊薄首 token 后的均值），至少 1
    # 注意：reasoning token 生成期间 KV 持续增长，此处用终点均值近似全程
    per_tok = _flops_decode_token(archprofile_obj, calib, tp=par.tp_size,
                                  kv_len=max(kv_base + output_tokens // 2, 1), ep=ep)
    if par.cp_mode == "dcp":
        per_tok = per_tok / cp

    prefill_time_s = prefill_flops / tflops
    comm_prefill = _comm_seconds(meta, fw, gpu, hardware, calib, eff_input)
    prefill_time_s += comm_prefill

    t_gpu_decode_step = per_tok * eff_batch / tflops
    comm_decode = _comm_seconds(meta, fw, gpu, hardware, calib, eff_batch)
    t_gpu_decode_step += comm_decode
    t_cpu_decode_step = cpu.per_token_cpu_seconds() * eff_batch + cpu.sched_step_seconds()
    decode_step_time_s = max(t_gpu_decode_step, t_cpu_decode_step)
    gpu_bound = t_gpu_decode_step >= t_cpu_decode_step

    if calib.get("decode_weights_bounded", True):
        # 显存带宽下限：decode 每 token 至少要把本卡分到的全部权重读一遍
        # （roofline：FLOPs 往往不足以表达 decode 的带宽瓶颈）
        param_bytes = archprofile_obj.weight_stats.total_params * DTYPE_BYTES.get(fw.quant, 2.0) / fw.tp_size / max(fw.pp_size, 1)
        t_stream = param_bytes / (gpu.mem_bw_gbps * 1e9)
        decode_step_time_s = max(decode_step_time_s, t_stream * eff_batch)
        if decode_step_time_s >= t_cpu_decode_step:
            gpu_bound = True

    if fw.spec_decode.enabled:
        # 一次验证 num_spec_tokens 个 draft token：命中 hr×n 个则少跑 n 个串行步
        hr = fw.spec_decode.draft_hit_rate
        max_speedup = float(calib.get("spec_decode", {}).get("max_speedup", 3.0))
        speedup = min(max(1.0, hr * fw.spec_decode.num_spec_tokens), max_speedup)
        decode_step_time_s /= speedup

    per_req_decode = decode_step_time_s / eff_batch
    throughput_tps = dp * eff_batch / max(decode_step_time_s, 1e-12)  # DP replicas in parallel

    chunk = fw.chunked_prefill.chunk_size_tokens if fw.chunked_prefill.enabled else eff_input
    first_chunk_flops = _flops_prefill(archprofile_obj, min(chunk, eff_input), max(num_req_replicas, 1), calib,
                                       tp=par.tp_size, ep=ep)
    first_chunk_time = first_chunk_flops / tflops
    # 排队等待：同一 replica 内排在前面的请求各占一个 chunk 窗口
    queue_wait = first_chunk_time * max(0, num_req_replicas - 1)
    ttft_s = first_chunk_time + queue_wait

    if reasoning_tokens > 0:
        # think/answer 拆分：think 段按独立 prefill 算，answer 时间 = 总 prefill - think
        think_flops = _flops_prefill(archprofile_obj, max(1, system_tokens + reasoning_tokens),
                                     max(num_req_replicas, 1), calib, tp=par.tp_size, ep=ep)
        think_time_s = think_flops / tflops
        ans_flops = _flops_prefill(archprofile_obj, prefill_input, max(num_req_replicas, 1), calib,
                                   tp=par.tp_size, ep=ep)
        answer_time_s = (ans_flops - think_flops) / tflops
    else:
        think_time_s = answer_time_s = 0.0

    return ComputeResult(
        prefill_flops=prefill_flops,
        decode_flops_per_token=per_tok,
        prefill_time_s=prefill_time_s,
        decode_step_time_s=decode_step_time_s,
        throughput_tps=throughput_tps,
        ttft_s=ttft_s,
        tpot_ms=per_req_decode * 1000.0,
        gpu_bound=gpu_bound,
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
        think_time_s=think_time_s,
        answer_time_s=answer_time_s,
        hardware=hardware,
        comm_time_s=comm_prefill + comm_decode,
    )
