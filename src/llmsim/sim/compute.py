from __future__ import annotations

from dataclasses import dataclass

from ..backends import CpuOverheadSpec, GPUSpec
from ..model.metadata import DTYPE_BYTES, ModelMeta, estimate_active_params
from .memory import load_calibration
from .config import FrameworkConfig, InferConfig


@dataclass
class ComputeResult:
    prefill_flops: int
    decode_flops_per_token: float
    prefill_time_s: float
    decode_step_time_s: float
    throughput_tps: float
    ttft_s: float
    tpot_ms: float
    gpu_bound: bool


def _utilization(fw: FrameworkConfig, gpu: GPUSpec, calib: dict) -> float:
    util = calib.get("utilization", {})
    base = float(util.get("default", 0.45))
    base = float(util.get("per_framework", {}).get(fw.framework, base))
    base = float(util.get("per_backend", {}).get(gpu.name, base))
    if fw.pp_size > 1:
        base *= float(calib.get("pp", {}).get("util_penalty", 0.9))
    return base


def _flops_prefill(meta: ModelMeta, input_tokens: int, num_requests: int, calib: dict,
                   tp: int = 1) -> int:
    tp = max(tp, 1)
    a_coef = float(calib.get("attention_coef", 1.0))
    active = estimate_active_params(meta)
    base = 2 * active * input_tokens * num_requests / tp
    attn = meta.num_hidden_layers * 4 * num_requests * (input_tokens ** 2) * meta.head_dim / tp
    return int(base + a_coef * attn)


def _flops_decode_token(meta: ModelMeta, calib: dict, tp: int = 1) -> float:
    a_coef = float(calib.get("attention_coef", 1.0))
    nq = meta.num_attention_heads // tp
    active = estimate_active_params(meta)
    return float(2 * active / max(tp, 1) + a_coef * meta.num_hidden_layers * 4 * nq * meta.head_dim)


def compute_estimate(meta: ModelMeta, fw: FrameworkConfig, gpu: GPUSpec,
                     cpu: CpuOverheadSpec, infer: InferConfig, calib: dict | None = None,
                     mem=None) -> ComputeResult:
    calib = calib or load_calibration()
    util = _utilization(fw, gpu, calib)
    tflops = gpu.effective_tflops(fw.quant) * util * 1e12

    num_req = fw.batch.num_requests
    input_tokens = infer.input_tokens
    output_tokens = infer.output_tokens

    eff_input = input_tokens
    if fw.prefix_caching.enabled:
        save = float(calib.get("prefix_caching", {}).get("save_ratio", 0.9))
        eff_input = max(1, int(input_tokens * (1 - fw.prefix_caching.prefix_hit_ratio * save)))

    prefill_flops = _flops_prefill(meta, eff_input, num_req, calib, tp=fw.tp_size)
    prefill_time_s = prefill_flops / tflops

    per_tok = _flops_decode_token(meta, calib, tp=fw.tp_size)
    eff_batch = min(num_req, fw.batch.max_num_seqs) or 1
    t_gpu_decode_step = per_tok * eff_batch / tflops
    t_cpu_decode_step = cpu.per_token_cpu_seconds() * eff_batch + cpu.sched_step_seconds()
    decode_step_time_s = max(t_gpu_decode_step, t_cpu_decode_step)
    gpu_bound = t_gpu_decode_step >= t_cpu_decode_step

    if calib.get("decode_weights_bounded", True):
        param_bytes = meta.n_params * DTYPE_BYTES.get(fw.quant, 2.0) / fw.tp_size / max(fw.pp_size, 1)
        t_stream = param_bytes / (gpu.mem_bw_gbps * 1e9)
        decode_step_time_s = max(decode_step_time_s, t_stream * eff_batch)
        if decode_step_time_s >= t_cpu_decode_step:
            gpu_bound = True

    if fw.spec_decode.enabled:
        hr = fw.spec_decode.draft_hit_rate
        max_speedup = float(calib.get("spec_decode", {}).get("max_speedup", 3.0))
        speedup = min(max(1.0, hr * fw.spec_decode.num_spec_tokens), max_speedup)
        decode_step_time_s /= speedup

    per_req_decode = decode_step_time_s / eff_batch
    throughput_tps = eff_batch / max(decode_step_time_s, 1e-12)

    chunk = fw.chunked_prefill.chunk_size_tokens if fw.chunked_prefill.enabled else eff_input
    first_chunk_flops = _flops_prefill(meta, min(chunk, eff_input), max(num_req, 1), calib,
                                       tp=fw.tp_size)
    first_chunk_time = first_chunk_flops / tflops
    queue_wait = first_chunk_time * max(0, num_req - 1) if num_req > 1 else 0.0
    ttft_s = first_chunk_time + queue_wait

    return ComputeResult(
        prefill_flops=prefill_flops,
        decode_flops_per_token=per_tok,
        prefill_time_s=prefill_time_s,
        decode_step_time_s=decode_step_time_s,
        throughput_tps=throughput_tps,
        ttft_s=ttft_s,
        tpot_ms=per_req_decode * 1000.0,
        gpu_bound=gpu_bound,
    )
