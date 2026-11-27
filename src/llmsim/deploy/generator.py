from __future__ import annotations

from dataclasses import dataclass

from ..model.metadata import ModelMeta
from ..sim.config import FrameworkConfig

_QUANT_ARG = {"bf16": "", "fp16": "", "fp8": "fp8", "int8": "bitsandbytes", "int4": "awq"}


@dataclass
class DeployPlan:
    framework: str
    command: str
    params: list[tuple[str, str]]
    notes: list[str]


def _vllm(model_path: str, meta: ModelMeta, fw: FrameworkConfig) -> DeployPlan:
    cmd = ["vllm", "serve", model_path]
    params: list[tuple[str, str]] = []
    if fw.tp_size > 1:
        cmd += ["--tensor-parallel-size", str(fw.tp_size)]
        params.append(("--tensor-parallel-size", str(fw.tp_size)))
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
    notes = [f"estimated params: {meta.n_params:,}, dtype {fw.quant}"]
    return DeployPlan(framework="vllm", command=" ".join(cmd), params=params, notes=notes)


def _sglang(model_path: str, meta: ModelMeta, fw: FrameworkConfig) -> DeployPlan:
    cmd = ["python", "-m", "sglang.launch_server", "--model-path", model_path]
    params: list[tuple[str, str]] = []
    cmd += ["--tp", str(fw.tp_size)]
    params.append(("--tp", str(fw.tp_size)))
    if fw.chunked_prefill.enabled:
        cmd += ["--chunked-prefill-size", str(fw.chunked_prefill.chunk_size_tokens)]
        params.append(("--chunked-prefill-size", str(fw.chunked_prefill.chunk_size_tokens)))
    if fw.spec_decode.enabled:
        cmd += ["--speculative-algorithm", "EAGLE"]
        params.append(("--speculative-algorithm", "EAGLE"))
    if fw.prefix_caching.enabled:
        cmd += ["--enable-prefix-caching"]
        params.append(("--enable-prefix-caching", "true"))
    qa = _QUANT_ARG.get(fw.quant, "")
    if qa:
        cmd += ["--quantization", qa]
        params.append(("--quantization", qa))
    return DeployPlan(framework="sglang", command=" ".join(cmd), params=params, notes=[])


def gen_deploy(model_path: str, meta: ModelMeta, fw: FrameworkConfig,
               framework: str | None = None) -> DeployPlan:
    f = (framework or fw.framework).lower()
    if f == "vllm":
        return _vllm(model_path, meta, fw)
    if f == "sglang":
        return _sglang(model_path, meta, fw)
    raise ValueError(f"unknown framework '{f}'")


def deploy_plan_to_text(plan: DeployPlan) -> str:
    return plan.command
