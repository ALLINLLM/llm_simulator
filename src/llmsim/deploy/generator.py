"""按 FrameworkConfig 生成 vLLM / sglang 启动命令（DeployPlan）。

命令参数与仿真建模的并行/优化开关一一映射；仿真中未展开的维度（如 PP、
sglang 下恒为 1 的 tp/dp）不额外生成对应 flag。
"""
from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, replace

from ..model.metadata import ModelMeta
from ..model.structure import validate_parallel
from ..config.config import FrameworkConfig

# quant → 框架 --quantization 参数映射；bf16/fp16 无需量化参数（空串跳过）
_QUANT_ARG = {"bf16": "", "fp16": "", "fp8": "fp8", "int8": "bitsandbytes", "int4": "awq"}


@dataclass
class DeployPlan:
    """部署计划：完整命令行 + 逐参数明细（便于展示/核对）+ 备注（参数量、world_size 等）。"""
    framework: str
    command: str
    params: list[tuple[str, str]]
    notes: list[str]


def _vllm(model_path: str, meta: ModelMeta, fw: FrameworkConfig,
          total_params: int | None = None, gpu_vendor: str | None = None) -> DeployPlan:
    """生成 vllm serve 命令。

    max-num-batched-tokens：开启 chunked prefill 时用 chunk_size（与 decode 混批
    的每步上限），否则用批配置的 max_num_batched_tokens。并行参数以 vLLM 0.31 为准。
    """
    cmd = ["vllm", "serve", model_path]
    params: list[tuple[str, str]] = []
    if fw.tp_size > 1:
        cmd += ["--tensor-parallel-size", str(fw.tp_size)]
        params.append(("--tensor-parallel-size", str(fw.tp_size)))
    par = fw.parallel
    for flag, size in [('--pipeline-parallel-size', par.pp_size),
                       ('--prefill-context-parallel-size', par.pcp_size),
                       ('--decode-context-parallel-size', par.dcp_size)]:
        if size > 1:
            cmd += [flag, str(size)]
            params.append((flag, str(size)))
    if par.enable_sp:
        cfg = json.dumps({'pass_config': {'enable_sp': True, 'sp_min_token_num': par.sp_min_tokens}})
        cmd += ['--compilation-config', shlex.quote(cfg)]
        params.append(('--compilation-config', cfg))
    if par.pcp_size > 1 and par.dcp_size > 1:
        kv_dtype = 'fp8' if gpu_vendor == 'amd' else 'fp8_ds_mla'
        cmd += ['--dcp-comm-backend', 'ag_rs', '--kv-cache-dtype', kv_dtype]
        params.extend([('--dcp-comm-backend', 'ag_rs'), ('--kv-cache-dtype', kv_dtype)])
    if fw.dp_size > 1:
        cmd += ["--data-parallel-size", str(fw.dp_size)]
        params.append(("--data-parallel-size", str(fw.dp_size)))
    if fw.ep_size > 1:
        cmd.append('--enable-expert-parallel')
        params.append(('--enable-expert-parallel', 'true'))
    # 投机解码以模型架构名作为 speculative method，并附起草 token 数
    if fw.chunked_prefill.enabled:
        cmd.append("--enable-chunked-prefill")
        params.append(("--enable-chunked-prefill", "true"))
    batched = fw.chunked_prefill.chunk_size_tokens if fw.chunked_prefill.enabled else fw.batch.max_num_batched_tokens
    cmd += ["--max-num-batched-tokens", str(batched)]
    params.append(("--max-num-batched-tokens", str(batched)))
    cmd += ["--max-num-seqs", str(fw.batch.max_num_seqs)]
    params.append(("--max-num-seqs", str(fw.batch.max_num_seqs)))
    if fw.spec_decode.enabled:
        v = f"{meta.architecture},n={fw.spec_decode.num_spec_tokens}"
        cmd.append(f"--speculative-config {v}")
        params.append(("--speculative-config", v))
    if fw.prefix_caching.enabled:
        cmd += ["--enable-prefix-caching"]
        params.append(("--enable-prefix-caching", "true"))
    qa = _QUANT_ARG.get(fw.quant, "")
    if qa:
        cmd += ["--quantization", qa]
        params.append(("--quantization", qa))
    params_note = f"dtype {fw.quant}"
    if total_params is not None:
        params_note = f"estimated params: {total_params:,}, " + params_note
    notes = [params_note,
             f"world_size={fw.parallel.world_size}",
             f"total_cards={fw.parallel.total_cards}"]
    return DeployPlan(framework="vllm", command=" ".join(cmd), params=params, notes=notes)


def _sglang(model_path: str, meta: ModelMeta, fw: FrameworkConfig) -> DeployPlan:
    """生成 sglang.launch_server 命令。

    --tp/--dp 恒输出（即使为 1）；prefill CP 与 decode CP 使用不同的参数；
    投机解码固定 EAGLE 算法（sglang 侧不按架构自动选择）。
    """
    cmd = ["python", "-m", "sglang.launch_server", "--model-path", model_path]
    params: list[tuple[str, str]] = []
    cmd += ["--tp", str(fw.tp_size)]
    params.append(("--tp", str(fw.tp_size)))
    cmd += ["--dp", str(fw.dp_size)]
    params.append(("--dp", str(fw.dp_size)))
    par = fw.parallel
    if par.pp_size > 1:
        cmd += ['--pp-size', str(par.pp_size)]
        params.append(('--pp-size', str(par.pp_size)))
    if par.pcp_size > 1:
        cmd += ['--enable-prefill-cp', '--attn-cp-size', str(par.pcp_size)]
        params.extend([('--enable-prefill-cp', 'true'), ('--attn-cp-size', str(par.pcp_size))])
    if par.dcp_size > 1:
        cmd += ['--dcp-size', str(par.dcp_size)]
        params.append(('--dcp-size', str(par.dcp_size)))
    if par.enable_sp:
        cmd += ['--enable-layernorm-sp', '--layernorm-sp-min-tokens', str(par.sp_min_tokens)]
        params.extend([('--enable-layernorm-sp', 'true'), ('--layernorm-sp-min-tokens', str(par.sp_min_tokens))])
    if fw.ep_size > 1:
        cmd += ["--ep", str(fw.ep_size)]
        params.append(("--ep", str(fw.ep_size)))
    if fw.chunked_prefill.enabled:
        cmd += ["--chunked-prefill-size", str(fw.chunked_prefill.chunk_size_tokens)]
        params.append(("--chunked-prefill-size", str(fw.chunked_prefill.chunk_size_tokens)))
    if fw.spec_decode.enabled:
        cmd += ["--speculative-algorithm", "EAGLE"]
        params.append(("--speculative-algorithm", "EAGLE"))
    if not fw.prefix_caching.enabled:
        cmd.append('--disable-radix-cache')
        params.append(('--disable-radix-cache', 'true'))
    qa = _QUANT_ARG.get(fw.quant, "")
    if qa:
        cmd += ["--quantization", qa]
        params.append(("--quantization", qa))
    notes = [f'world_size={par.world_size}', f'total_cards={par.total_cards}']
    if par.enable_sp or par.pcp_size > 1 or par.dcp_size > 1:
        notes.append('SGLang LayerNorm SP 和 CP 取决于模型实现、注意力后端和版本，请核对启动日志。')
    return DeployPlan(framework="sglang", command=" ".join(cmd), params=params, notes=notes)


def gen_deploy(model_path: str, meta: ModelMeta, fw: FrameworkConfig,
               framework: str | None = None,
               total_params: int | None = None, *, gpu_vendor: str | None = None) -> DeployPlan:
    """按 framework 生成部署计划；显式 framework 参数优先于 fw.framework。"""
    if fw.quant == "fp4":
        raise ValueError("fp4 is for simulation only; deployment requires a checkpoint-specific FP4 format")
    f = (framework or fw.framework).lower()
    if f != fw.framework:
        fw = replace(fw, framework=f)
    validate_parallel(meta, fw.parallel)
    if f == "vllm":
        return _vllm(model_path, meta, fw, total_params=total_params, gpu_vendor=gpu_vendor)
    if f == "sglang":
        return _sglang(model_path, meta, fw)
    raise ValueError(f"unknown framework '{f}'")
