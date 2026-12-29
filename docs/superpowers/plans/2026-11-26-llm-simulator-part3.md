# llmsim 实现计划 — Part 3（Tasks 10-14：sim + deploy 模块）

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> 接 `2026-11-26-llm-simulator.md`。规范见 `docs/superpowers/specs/2026-11-26-llm-simulator-design.md`。

执行前确认已完成 Task 1-9。

---

### Task 10: sim 配置 dataclass（FrameworkConfig / SimConfig）

**Files:**
- Create: `src/llmsim/sim/__init__.py`
- Create: `src/llmsim/sim/config.py`
- Test: `tests/test_sim_config.py`

**Interfaces:**
- Consumes: `CpuOverheadSpec`
- Produces:
  - `BatchConfig(num_requests:int=100, max_num_seqs:int=64, max_num_batched_tokens:int=8192, scheduling:str='fcfs')`
  - `ChunkedPrefillConfig(enabled:bool=True, chunk_size_tokens:int=2048)`
  - `SpecDecodeConfig(enabled:bool=False, num_spec_tokens:int=3, draft_hit_rate:float=0.8)`
  - `PrefixCachingConfig(enabled:bool=True, prefix_hit_ratio:float=0.0)`
  - `FrameworkConfig(framework:str='vllm', batch=..., chunked_prefill=..., tp_size:int=1, pp_size:int=1, spec_decode=..., prefix_caching=..., quant:str='bf16', max_model_len:int|None=None)`（框架/量化非法值抛 `ValueError`）
  - `InferConfig(input_tokens:int=512, output_tokens:int=256)`
  - `SimConfig(backend_name:str='h200', cpu=CpuOverheadSpec(), framework=..., infer=..., gpu_yaml:str|None=None, calib_yaml:str|None=None)`
  - `framework_from_dict(d: dict) -> FrameworkConfig`
  - `sim_config_from_dict(d: dict) -> SimConfig`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_sim_config.py
import pytest
from llmsim.sim.config import (
    FrameworkConfig, SimConfig, InferConfig, framework_from_dict, sim_config_from_dict,
)

def test_framework_basic():
    fw = FrameworkConfig()
    assert fw.framework == "vllm"
    assert fw.chunked_prefill.enabled is True

def test_framework_from_dict():
    d = {"name": "sglang", "tp_size": 2, "pp_size": 1,
         "chunked_prefill": {"enabled": True, "chunk_size_tokens": 1024},
         "batch": {"num_requests": 50, "max_num_seqs": 32},
         "spec_decode": {"enabled": True, "num_spec_tokens": 5, "draft_hit_rate": 0.9},
         "prefix_caching": {"enabled": True, "prefix_hit_ratio": 0.3},
         "quant": "fp8"}
    fw = framework_from_dict(d)
    assert fw.framework == "sglang"
    assert fw.tp_size == 2
    assert fw.chunked_prefill.chunk_size_tokens == 1024
    assert fw.batch.num_requests == 50
    assert fw.spec_decode.num_spec_tokens == 5
    assert fw.prefix_caching.prefix_hit_ratio == 0.3
    assert fw.quant == "fp8"

def test_sim_config_from_dict():
    d = {"backend": "h200",
         "cpu": {"num_sched_cores": 16, "sched_cost_us_per_step": 20, "us_per_token_cpu": 2.0},
         "framework": {"name": "vllm"},
         "infer": {"input_tokens": 128, "output_tokens": 64}}
    sc = sim_config_from_dict(d)
    assert sc.backend_name == "h200"
    assert sc.cpu.num_sched_cores == 16
    assert sc.infer.output_tokens == 64

def test_invalid_framework_raises():
    with pytest.raises(ValueError):
        FrameworkConfig(framework="badfw")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_sim_config.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 sim/config.py**

```python
# src/llmsim/sim/__init__.py
from .config import (
    BatchConfig, ChunkedPrefillConfig, FrameworkConfig, InferConfig,
    PrefixCachingConfig, SimConfig, SpecDecodeConfig,
    framework_from_dict, sim_config_from_dict,
)

__all__ = ["BatchConfig", "ChunkedPrefillConfig", "FrameworkConfig", "InferConfig",
           "PrefixCachingConfig", "SimConfig", "SpecDecodeConfig",
           "framework_from_dict", "sim_config_from_dict"]
```

```python
# src/llmsim/sim/config.py
from __future__ import annotations

from dataclasses import dataclass, field

from ..backends import CpuOverheadSpec

VALID_FRAMEWORKS = ("vllm", "sglang")
VALID_QUANTS = ("bf16", "fp16", "fp8", "int8", "int4")


@dataclass
class BatchConfig:
    num_requests: int = 100
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 8192
    scheduling: str = "fcfs"


@dataclass
class ChunkedPrefillConfig:
    enabled: bool = True
    chunk_size_tokens: int = 2048


@dataclass
class SpecDecodeConfig:
    enabled: bool = False
    num_spec_tokens: int = 3
    draft_hit_rate: float = 0.8


@dataclass
class PrefixCachingConfig:
    enabled: bool = True
    prefix_hit_ratio: float = 0.0


@dataclass
class FrameworkConfig:
    framework: str = "vllm"
    batch: BatchConfig = field(default_factory=BatchConfig)
    chunked_prefill: ChunkedPrefillConfig = field(default_factory=ChunkedPrefillConfig)
    tp_size: int = 1
    pp_size: int = 1
    spec_decode: SpecDecodeConfig = field(default_factory=SpecDecodeConfig)
    prefix_caching: PrefixCachingConfig = field(default_factory=PrefixCachingConfig)
    quant: str = "bf16"
    max_model_len: int | None = None

    def __post_init__(self):
        if self.framework not in VALID_FRAMEWORKS:
            raise ValueError(f"framework must be one of {VALID_FRAMEWORKS}, got {self.framework}")
        if self.quant not in VALID_QUANTS:
            raise ValueError(f"quant must be one of {VALID_QUANTS}, got {self.quant}")


@dataclass
class InferConfig:
    input_tokens: int = 512
    output_tokens: int = 256


@dataclass
class SimConfig:
    backend_name: str = "h200"
    cpu: CpuOverheadSpec = field(default_factory=CpuOverheadSpec)
    framework: FrameworkConfig = field(default_factory=FrameworkConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    gpu_yaml: str | None = None
    calib_yaml: str | None = None


def _batch_from_dict(d) -> BatchConfig:
    d = d or {}
    return BatchConfig(
        num_requests=int(d.get("num_requests", 100)),
        max_num_seqs=int(d.get("max_num_seqs", 64)),
        max_num_batched_tokens=int(d.get("max_num_batched_tokens", 8192)),
        scheduling=str(d.get("scheduling", "fcfs")),
    )


def _chunk_from_dict(d) -> ChunkedPrefillConfig:
    d = d or {}
    return ChunkedPrefillConfig(
        enabled=bool(d.get("enabled", True)),
        chunk_size_tokens=int(d.get("chunk_size_tokens", 2048)),
    )


def _spec_from_dict(d) -> SpecDecodeConfig:
    d = d or {}
    return SpecDecodeConfig(
        enabled=bool(d.get("enabled", False)),
        num_spec_tokens=int(d.get("num_spec_tokens", 3)),
        draft_hit_rate=float(d.get("draft_hit_rate", 0.8)),
    )


def _prefix_from_dict(d) -> PrefixCachingConfig:
    d = d or {}
    return PrefixCachingConfig(
        enabled=bool(d.get("enabled", True)),
        prefix_hit_ratio=float(d.get("prefix_hit_ratio", 0.0)),
    )


def framework_from_dict(d: dict) -> FrameworkConfig:
    d = d or {}
    return FrameworkConfig(
        framework=str(d.get("name", "vllm")),
        batch=_batch_from_dict(d.get("batch")),
        chunked_prefill=_chunk_from_dict(d.get("chunked_prefill")),
        tp_size=int(d.get("tp_size", 1)),
        pp_size=int(d.get("pp_size", 1)),
        spec_decode=_spec_from_dict(d.get("spec_decode")),
        prefix_caching=_prefix_from_dict(d.get("prefix_caching")),
        quant=str(d.get("quant", "bf16")),
        max_model_len=d.get("max_model_len"),
    )


def sim_config_from_dict(d: dict) -> SimConfig:
    d = d or {}
    cpu_d = d.get("cpu") or {}
    cpu = CpuOverheadSpec(
        num_sched_cores=int(cpu_d.get("num_sched_cores", 8)),
        sched_cost_us_per_step=float(cpu_d.get("sched_cost_us_per_step", 50.0)),
        us_per_token_cpu=float(cpu_d.get("us_per_token_cpu", 1.0)),
    )
    infer_d = d.get("infer") or {}
    infer = InferConfig(
        input_tokens=int(infer_d.get("input_tokens", 512)),
        output_tokens=int(infer_d.get("output_tokens", 256)),
    )
    return SimConfig(
        backend_name=str(d.get("backend", "h200")),
        cpu=cpu,
        framework=framework_from_dict(d.get("framework")),
        infer=infer,
        gpu_yaml=d.get("gpu_yaml"),
        calib_yaml=d.get("calib_yaml"),
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_sim_config.py -q`
Expected: 4 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/sim tests/test_sim_config.py
git commit -m "feat: add sim config dataclasses"
```

---

### Task 11: 显存模型

**Files:**
- Create: `src/llmsim/sim/memory.py`
- Test: `tests/test_memory.py`

**Interfaces:**
- Consumes: `ModelMeta`, `FrameworkConfig`, `GPUSpec`, `DTYPE_BYTES`, calibration
- Produces:
  - `load_calibration(yaml_path=None) -> dict`
  - `MemoryBreakdown` dataclass: `weights_gb, kv_cache_gb, activation_gb, overhead_gb, total_gb, vram_per_card_gb, cards_needed, fits_single, per_card_detail:dict`
  - `compute_memory(meta, fw, gpu, calib=None) -> MemoryBreakdown`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_memory.py
from llmsim.sim.memory import compute_memory, load_calibration
from llmsim.sim.config import FrameworkConfig, BatchConfig, ChunkedPrefillConfig
from llmsim.model.metadata import ModelMeta
from llmsim.backends import get_gpu

def meta():
    m = ModelMeta(architecture="ZForCausalLM", model_type="z",
                  num_hidden_layers=4, hidden_size=256, num_attention_heads=8,
                  num_key_value_heads=4, head_dim=32, intermediate_size=1024,
                  vocab_size=2000, max_position_embeddings=512, dtype="bf16")
    m.n_params = 100_000
    return m

def test_weights_scale():
    mem = compute_memory(meta(), FrameworkConfig(), get_gpu("h200"))
    assert mem.weights_gb > 0
    assert mem.kv_cache_gb > 0

def test_tp_splits_weights():
    mem1 = compute_memory(meta(), FrameworkConfig(tp_size=1), get_gpu("h200"))
    mem4 = compute_memory(meta(), FrameworkConfig(tp_size=4), get_gpu("h200"))
    assert mem4.weights_gb < mem1.weights_gb
    assert mem4.kv_cache_gb < mem1.kv_cache_gb

def test_chunked_reduces_activation():
    a = compute_memory(meta(), FrameworkConfig(chunked_prefill=ChunkedPrefillConfig(enabled=False)),
                       get_gpu("h200"))
    b = compute_memory(meta(), FrameworkConfig(chunked_prefill=ChunkedPrefillConfig(enabled=True, chunk_size_tokens=256)),
                       get_gpu("h200"))
    assert b.activation_gb < a.activation_gb

def test_cards_needed():
    m = meta()
    fw = FrameworkConfig(batch=BatchConfig(max_num_seqs=4, num_requests=4),
                         chunked_prefill=ChunkedPrefillConfig(enabled=True, chunk_size_tokens=128))
    mem = compute_memory(m, fw, get_gpu("h200"))
    assert mem.fits_single is True
    assert mem.cards_needed == 1

def test_calibration_loads():
    c = load_calibration()
    assert "utilization" in c and "dtype_bytes" in c
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_memory.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 memory.py**

```python
# src/llmsim/sim/memory.py
from __future__ import annotations

import math
from dataclasses import dataclass

from ..backends import GPUSpec
from ..model.metadata import DTYPE_BYTES, ModelMeta
from ..util.io import load_yaml, pkg_config_path
from .config import FrameworkConfig


def load_calibration(yaml_path=None) -> dict:
    if yaml_path:
        return load_yaml(yaml_path)
    return load_yaml(pkg_config_path("calibration.yaml"))


@dataclass
class MemoryBreakdown:
    weights_gb: float
    kv_cache_gb: float
    activation_gb: float
    overhead_gb: float
    total_gb: float
    vram_per_card_gb: float
    cards_needed: int
    fits_single: bool
    per_card_detail: dict


def _kv_bytes_per_token(meta: ModelMeta, dt: str, tp: int) -> float:
    nkv = meta.num_key_value_heads // tp
    return 2.0 * meta.num_hidden_layers * nkv * meta.head_dim * DTYPE_BYTES[dt]


def compute_memory(meta: ModelMeta, fw: FrameworkConfig, gpu: GPUSpec,
                   calib: dict | None = None) -> MemoryBreakdown:
    calib = calib or load_calibration()
    dt = fw.quant
    dt_bytes = DTYPE_BYTES[dt]
    tp = fw.tp_size

    weights_gb = meta.n_params * dt_bytes / tp / 1e9

    max_model_len = fw.max_model_len or meta.max_position_embeddings
    kv_tokens = fw.batch.max_num_seqs * max_model_len
    kv_gb = _kv_bytes_per_token(meta, dt, tp) * kv_tokens / 1e9

    frag_kv = float(calib.get("fragmentation", {}).get("kv_frag_ratio", 0.05))
    peak_tokens = fw.chunked_prefill.chunk_size_tokens if fw.chunked_prefill.enabled \
        else fw.batch.max_num_batched_tokens
    act_overhead = float(calib.get("fragmentation", {}).get("act_overhead_ratio", 0.15))
    act_gb = peak_tokens * meta.hidden_size * meta.num_hidden_layers * dt_bytes * act_overhead / 1e9

    overhead_gb = kv_gb * frag_kv
    total_gb = weights_gb + kv_gb + act_gb + overhead_gb

    vram = gpu.vram_per_card_gb
    cards_needed = max(1, math.ceil(total_gb / vram))
    return MemoryBreakdown(
        weights_gb=weights_gb, kv_cache_gb=kv_gb, activation_gb=act_gb,
        overhead_gb=overhead_gb, total_gb=total_gb,
        vram_per_card_gb=vram, cards_needed=cards_needed,
        fits_single=total_gb <= vram,
        per_card_detail={"kv_bytes_per_token": _kv_bytes_per_token(meta, dt, tp),
                         "max_model_len": max_model_len, "peak_tokens": peak_tokens,
                         "dtype_bytes": float(dt_bytes)},
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_memory.py -q`
Expected: 5 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/sim/memory.py tests/test_memory.py
git commit -m "feat: add memory model"
```

---

### Task 12: 计算模型（FLOPs/时延/吞吐）

**Files:**
- Create: `src/llmsim/sim/compute.py`
- Modify: `src/llmsim/model/metadata.py`（新增 `estimate_active_params`）、`src/llmsim/model/__init__.py`（导出）
- Test: `tests/test_compute.py`
- Modify: `tests/test_metadata.py`（新增 1 个激活参数测试）

**Interfaces:**
- Consumes: `ModelMeta`, `FrameworkConfig`, `GPUSpec`, `CpuOverheadSpec`, `InferConfig`, calibration；新增 `estimate_active_params(meta) -> int`（本任务实现于 `model/metadata.py`）
- Produces:
  - `ComputeResult` dataclass: `prefill_flops:int, decode_flops_per_token:float, prefill_time_s:float, decode_step_time_s:float, throughput_tps:float, ttft_s:float, tpot_ms:float, gpu_bound:bool`
  - `compute_estimate(meta, fw, gpu, cpu, infer, calib=None, mem=None) -> ComputeResult`
- **稀疏激活参数需求（用户补充）**：MoE/稀疏架构（如 DeepSeek）每 token 只激活 `num_experts_per_tok` 个 expert，FLOPs 必须用**激活参数**而非全量参数。新增：

```python
# src/llmsim/model/metadata.py （本任务新增，紧随 estimate_num_params）
def estimate_active_params(meta: ModelMeta) -> int:
    h = meta.hidden_size
    ih = meta.intermediate_size
    nh, nkv = meta.num_attention_heads, meta.num_key_value_heads
    kv_ratio = nkv / nh
    attn_per_layer = h * (h + 2 * h * kv_ratio) + h * h
    norm_per_layer = 2 * h
    if not meta.is_moe:
        per_layer = attn_per_layer + 3 * h * ih + norm_per_layer
        return meta.vocab_size * h + per_layer * meta.num_hidden_layers + h
    mi = meta.moe_intermediate_size or ih
    experts = meta.num_experts or 0
    topk = max(1, min(meta.num_experts_per_tok or 1, experts)) if experts else 1
    per_expert = 3 * h * mi
    router = h * max(experts, 1)
    shared = 3 * h * ih * meta.num_shared_experts if (meta.num_shared_experts or 0) > 0 else 0
    per_layer = attn_per_layer + per_expert * topk + router + shared + norm_per_layer
    return meta.vocab_size * h + per_layer * meta.num_hidden_layers + h
```

并在 `src/llmsim/model/__init__.py` 导出 `estimate_active_params`。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_compute.py
from llmsim.sim.compute import compute_estimate
from llmsim.sim.config import (FrameworkConfig, InferConfig, SpecDecodeConfig, PrefixCachingConfig)
from llmsim.backends import get_gpu, CpuOverheadSpec
from llmsim.model.metadata import ModelMeta, estimate_active_params

def meta():
    m = ModelMeta(architecture="QForCausalLM", model_type="q",
                  num_hidden_layers=2, hidden_size=128, num_attention_heads=8,
                  num_key_value_heads=4, head_dim=16, intermediate_size=512,
                  vocab_size=1000, max_position_embeddings=1024)
    m.n_params = 250_000
    return m

def test_basic_result_positive():
    r = compute_estimate(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(),
                         InferConfig(input_tokens=64, output_tokens=32))
    assert r.ttft_s > 0 and r.tpot_ms > 0 and r.throughput_tps > 0
    assert r.prefill_flops > 0

def test_faster_gpu_faster():
    r1 = compute_estimate(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    r2 = compute_estimate(meta(), FrameworkConfig(), get_gpu("b200"), CpuOverheadSpec(), InferConfig(32, 16))
    assert r2.prefill_time_s < r1.prefill_time_s

def test_cpu_overhead_adds():
    r1 = compute_estimate(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(us_per_token_cpu=0.01), InferConfig(32, 16))
    r2 = compute_estimate(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(us_per_token_cpu=100.0), InferConfig(32, 16))
    assert r2.tpot_ms > r1.tpot_ms or r2.throughput_tps <= r1.throughput_tps

def test_spec_decode_speedup():
    base = FrameworkConfig()
    sp = FrameworkConfig(spec_decode=SpecDecodeConfig(enabled=True, num_spec_tokens=4, draft_hit_rate=0.9))
    r1 = compute_estimate(meta(), base, get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 64))
    r2 = compute_estimate(meta(), sp, get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 64))
    assert r2.tpot_ms < r1.tpot_ms

def test_prefix_caching_reduces_prefill():
    base = FrameworkConfig()
    pc = FrameworkConfig(prefix_caching=PrefixCachingConfig(enabled=True, prefix_hit_ratio=0.5))
    r1 = compute_estimate(meta(), base, get_gpu("h200"), CpuOverheadSpec(), InferConfig(64, 16))
    r2 = compute_estimate(meta(), pc, get_gpu("h200"), CpuOverheadSpec(), InferConfig(64, 16))
    assert r2.prefill_time_s < r1.prefill_time_s

def test_tp_reduces_time():
    r1 = compute_estimate(meta(), FrameworkConfig(tp_size=1), get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    r2 = compute_estimate(meta(), FrameworkConfig(tp_size=2), get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    assert r2.prefill_time_s <= r1.prefill_time_s

def test_moe_decode_flops_use_active_params():
    m = meta()
    m.num_experts = 4
    m.num_experts_per_tok = 2
    m.moe_intermediate_size = 128
    r = compute_estimate(m, FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    active = estimate_active_params(m)
    assert active < m.n_params
    assert r.decode_flops_per_token > 2 * active
    assert r.decode_flops_per_token < 2 * m.n_params
```

在 `tests/test_metadata.py` 末尾追加（需把 import 改为含 `estimate_active_params`）：

```python
def test_active_params_dense_equals_total_and_moe_less():
    m1 = extract_model_meta(LLAMA)
    assert estimate_active_params(m1) == estimate_num_params(m1)
    moe_cfg = dict(LLAMA)
    moe_cfg.update({"num_local_experts": 8, "num_experts_per_tok": 2,
                    "moe_intermediate_size": 11008 // 4})
    m2 = extract_model_meta(moe_cfg)
    assert estimate_active_params(m2) < estimate_num_params(m2)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_compute.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 compute.py**

```python
# src/llmsim/sim/compute.py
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


def _flops_prefill(meta: ModelMeta, input_tokens: int, num_requests: int, calib: dict) -> int:
    a_coef = float(calib.get("attention_coef", 1.0))
    active = estimate_active_params(meta)
    base = 2 * active * input_tokens * num_requests
    attn = meta.num_hidden_layers * 4 * num_requests * (input_tokens ** 2) * meta.head_dim
    return int(base + a_coef * attn)


def _flops_decode_token(meta: ModelMeta, calib: dict, tp: int = 1) -> float:
    a_coef = float(calib.get("attention_coef", 1.0))
    nq = meta.num_attention_heads // tp
    active = estimate_active_params(meta)
    return float(2 * active + a_coef * meta.num_hidden_layers * 4 * nq * meta.head_dim)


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

    prefill_flops = _flops_prefill(meta, eff_input, num_req, calib)
    prefill_time_s = prefill_flops / tflops

    per_tok = _flops_decode_token(meta, calib, tp=fw.tp_size)
    eff_batch = min(num_req, fw.batch.max_num_seqs) or 1
    t_gpu_decode_step = per_tok * eff_batch / tflops
    t_cpu_decode_step = cpu.per_token_cpu_seconds() * eff_batch + cpu.sched_step_seconds()
    decode_step_time_s = max(t_gpu_decode_step, t_cpu_decode_step)
    gpu_bound = t_gpu_decode_step >= t_cpu_decode_step

    if calib.get("decode_weights_bounded", True):
        param_bytes = meta.n_params * DTYPE_BYTES.get(fw.quant, 2.0) / fw.tp_size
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
    first_chunk_flops = _flops_prefill(meta, min(chunk, eff_input), max(num_req, 1), calib)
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
```

> 物理含义说明：`tpot_ms` 为单请求每 token 解码时延；`throughput_tps` 为系统级解码吞吐；`ttft_s` 为首 chunk 完成+排队等待。`DTYPE_BYTES` 已在文件头从 `llmsim.model.metadata` 导入。

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_compute.py tests/test_metadata.py -q`
Expected: 7 passed (compute), 8 passed (metadata，含新增 `estimate_active_params` 相关 1 例)

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/sim/compute.py tests/test_compute.py
git commit -m "feat: add compute model (flops/latency/throughput)"
```

---

### Task 13: sim 引擎（组合 + 报告结构）

**Files:**
- Create: `src/llmsim/sim/engine.py`
- Test: `tests/test_engine.py`

**Interfaces:**
- Consumes: `compute_memory`, `compute_estimate`, `GPUSpec`, `FrameworkConfig`, `ModelMeta`, `CpuOverheadSpec`, `InferConfig`, calibration
- Produces:
  - `AnalysisResult` dataclass: `meta, gpu, fw, memory, compute, warnings:list[str]`
  - `issue_levels(issues) -> dict[str,int]`
  - `run_analysis(meta, fw, gpu, cpu, infer, calib=None, issues=None) -> AnalysisResult`
  - `analysis_to_dict(result) -> dict`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_engine.py
from llmsim.sim.engine import run_analysis, analysis_to_dict, issue_levels
from llmsim.sim.config import FrameworkConfig, InferConfig
from llmsim.backends import get_gpu, CpuOverheadSpec
from llmsim.model.metadata import ModelMeta

def meta():
    m = ModelMeta(architecture="RForCausalLM", model_type="r",
                  num_hidden_layers=1, hidden_size=64, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, intermediate_size=256,
                  vocab_size=1000, max_position_embeddings=512)
    m.n_params = 50_000
    return m

def test_run_analysis_fields():
    a = run_analysis(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(),
                     InferConfig(32, 16))
    assert a.memory.total_gb > 0 and a.compute.ttft_s > 0
    assert isinstance(a.warnings, list)

def test_analysis_to_dict():
    a = run_analysis(meta(), FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(),
                     InferConfig(32, 16))
    d = analysis_to_dict(a)
    assert "memory" in d and "compute" in d and "gpu" in d

def test_issue_levels():
    from llmsim.graph.infershape import ValidationIssue
    counts = issue_levels([ValidationIssue("error", "a", "m"),
                           ValidationIssue("info", "b", "n")])
    assert counts["error"] == 1 and counts["info"] == 1 and counts["warn"] == 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_engine.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 engine.py，并更新 `sim/__init__.py`**

```python
# src/llmsim/sim/__init__.py  —— 改写为（追加 memory/compute/engine 导出）
from .compute import ComputeResult, compute_estimate
from .config import (
    BatchConfig, ChunkedPrefillConfig, FrameworkConfig, InferConfig,
    PrefixCachingConfig, SimConfig, SpecDecodeConfig,
    framework_from_dict, sim_config_from_dict,
)
from .engine import AnalysisResult, analysis_to_dict, run_analysis
from .memory import MemoryBreakdown, compute_memory, load_calibration

__all__ = ["ComputeResult", "compute_estimate", "BatchConfig", "ChunkedPrefillConfig",
           "FrameworkConfig", "InferConfig", "PrefixCachingConfig", "SimConfig",
           "SpecDecodeConfig", "framework_from_dict", "sim_config_from_dict",
           "AnalysisResult", "analysis_to_dict", "run_analysis",
           "MemoryBreakdown", "compute_memory", "load_calibration"]
```

```python
# src/llmsim/sim/engine.py
from __future__ import annotations

from dataclasses import dataclass, field

from ..backends import CpuOverheadSpec, GPUSpec
from ..model.metadata import ModelMeta
from ..util.io import dataclass_dict
from .compute import ComputeResult, compute_estimate
from .config import FrameworkConfig, InferConfig
from .memory import MemoryBreakdown, compute_memory, load_calibration


@dataclass
class AnalysisResult:
    meta: ModelMeta
    gpu: GPUSpec
    fw: FrameworkConfig
    memory: MemoryBreakdown
    compute: ComputeResult
    warnings: list[str] = field(default_factory=list)


def issue_levels(issues) -> dict[str, int]:
    out = {"error": 0, "warn": 0, "info": 0}
    for i in issues or []:
        out[i.level] = out.get(i.level, 0) + 1
    return out


def run_analysis(meta, fw, gpu, cpu, infer, calib=None, issues=None) -> AnalysisResult:
    calib = calib or load_calibration()
    memory = compute_memory(meta, fw, gpu, calib)
    compute = compute_estimate(meta, fw, gpu, cpu, infer, calib, mem=memory)
    warnings: list[str] = []
    if not memory.fits_single:
        warnings.append(f"memory {memory.total_gb:.1f}GB > card {memory.vram_per_card_gb:.1f}GB; "
                        f"need >= {memory.cards_needed} cards")
    return AnalysisResult(meta=meta, gpu=gpu, fw=fw, memory=memory,
                          compute=compute, warnings=warnings)


def analysis_to_dict(result: AnalysisResult) -> dict:
    return {
        "model": dataclass_dict(result.meta),
        "gpu": dataclass_dict(result.gpu),
        "framework": dataclass_dict(result.fw),
        "memory": dataclass_dict(result.memory),
        "compute": dataclass_dict(result.compute),
        "warnings": list(result.warnings),
    }
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_engine.py -q`
Expected: 3 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/sim tests/test_engine.py
git commit -m "feat: add sim engine and report dict"
```

---

### Task 14: 部署命令生成（vLLM / sglang）

**Files:**
- Create: `src/llmsim/deploy/__init__.py`
- Create: `src/llmsim/deploy/generator.py`
- Test: `tests/test_deploy.py`

**Interfaces:**
- Consumes: `ModelMeta`, `FrameworkConfig`
- Produces:
  - `DeployPlan` dataclass: `framework:str, command:str, params:list[tuple[str,str]], notes:list[str]`
  - `gen_deploy(model_path: str, meta: ModelMeta, fw: FrameworkConfig, framework: str|None=None) -> DeployPlan`
  - `deploy_plan_to_text(plan: DeployPlan) -> str`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_deploy.py
from llmsim.deploy.generator import gen_deploy, deploy_plan_to_text
from llmsim.sim.config import FrameworkConfig, ChunkedPrefillConfig, SpecDecodeConfig
from llmsim.model.metadata import ModelMeta

def meta():
    return ModelMeta(architecture="SForCausalLM", model_type="s",
                     num_hidden_layers=1, hidden_size=64, num_attention_heads=4,
                     num_key_value_heads=4, head_dim=16, intermediate_size=256,
                     vocab_size=1000, max_position_embeddings=512)

def test_vllm_command_contains_flags():
    fw = FrameworkConfig(framework="vllm", tp_size=2,
                         chunked_prefill=ChunkedPrefillConfig(enabled=True, chunk_size_tokens=1024))
    plan = gen_deploy("/models/m", meta(), fw)
    assert plan.command.startswith("vllm serve")
    assert "--tensor-parallel-size 2" in plan.command
    assert "--enable-chunked-prefill" in plan.command
    assert "--max-num-batched-tokens 1024" in plan.command
    assert "max-num-seqs 64" in plan.command

def test_sglang_command_contains_flags():
    fw = FrameworkConfig(framework="sglang", tp_size=4,
                         chunked_prefill=ChunkedPrefillConfig(enabled=True, chunk_size_tokens=512))
    plan = gen_deploy("/models/m", meta(), fw)
    assert plan.command.startswith("python -m sglang.launch_server")
    assert "--tp 4" in plan.command
    assert "--chunked-prefill-size 512" in plan.command

def test_spec_decode_flag():
    fw = FrameworkConfig(framework="vllm",
                         spec_decode=SpecDecodeConfig(enabled=True, num_spec_tokens=5))
    plan = gen_deploy("/models/m", meta(), fw)
    assert "speculative-config" in plan.command

def test_plan_notes_and_text():
    plan = gen_deploy("/models/m", meta(), FrameworkConfig())
    assert isinstance(plan.notes, list)
    assert "vllm serve" in deploy_plan_to_text(plan)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_deploy.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 generator.py**

```python
# src/llmsim/deploy/__init__.py
from .generator import DeployPlan, deploy_plan_to_text, gen_deploy

__all__ = ["DeployPlan", "gen_deploy", "deploy_plan_to_text"]
```

```python
# src/llmsim/deploy/generator.py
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
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_deploy.py -q`
Expected: 4 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/deploy tests/test_deploy.py
git commit -m "feat: add vLLM/sglang deploy command generation"
```
