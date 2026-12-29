# FP8 DeepSeek Support Implementation Plan

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add mixed-precision FP8 weight accounting and full DeepSeek V3/R1, V3.2, V4 architecture support (param stats, graph construction, infershape, memory/report) to llmsim.

**Architecture:** A `model/profiles/` registry keyed by `model_type`; each profile owns config extraction, per-component param/dtype accounting, KV-cache formula, and graph op templates. Generic dense/MoE behavior is migrated unchanged into a default profile so existing models have zero regression. `QuantSpec` + `WeightStats` are shared value objects consumed by memory, compute, and report.

**Tech Stack:** Python >=3.10, stdlib dataclasses, pytest, pyyaml. No new runtime dependencies.

## Global Constraints

- Config-only policy: never download weights; all numbers are formula estimates from `config.json`.
- Keep public API backward compatible: `DTYPE_BYTES`, `estimate_num_params`, `estimate_active_params`, `extract_model_meta`, `build_graph`, `run_analysis` signatures unchanged.
- Active params default to "including embedding" in `estimate_active_params`; official dual口径 exposed via `meta.weight_stats`.
- FP8 block scale overhead is an approximation documented as such; `ue8m0 = 1 byte`, `float = 4 bytes`.
- V4 default layer schedule when config omits it: first 2 layers sliding, then CSA/HCA alternating; first 3 MoE layers hash_moe.
- Tests run with `.venv/bin/python -m pytest` from repo root; network/trace marks stay skipped by default.
- Do not commit unless the user explicitly asks; commit steps below are for a human-approved workflow.

---

### Task 1: QuantSpec and WeightStats value objects

**Files:**
- Create: `src/llmsim/model/quant.py`
- Create: `src/llmsim/model/stats.py`
- Test: `tests/test_quant.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `QuantSpec.from_config(config) -> QuantSpec`, `QuantSpec.bytes_for(params, dtype) -> float`, `WeightComponent`, `WeightStats.build(components, mtp_names, embed_params) -> WeightStats`, `WeightStats.bytes_with_quant(quant) -> float`, `DTYPE_BYTES` (re-exported by `metadata.py` in Task 3).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_quant.py
import pytest
from llmsim.model.quant import QuantSpec, DTYPE_BYTES
from llmsim.model.stats import WeightComponent, WeightStats

FP8_CFG = {
    "quantization_config": {
        "quant_method": "fp8", "fmt": "e4m3",
        "weight_block_size": [128, 128], "scale_fmt": "ue8m0",
        "modules_to_not_convert": ["lm_head"],
    },
}

def test_quant_spec_from_fp8_config():
    q = QuantSpec.from_config(FP8_CFG)
    assert q.method == "fp8"
    assert q.block == (128, 128)
    assert q.scale_bytes == 1.0
    assert q.excluded == ("lm_head",)

def test_quant_spec_defaults_bf16():
    assert QuantSpec.from_config({}).method == "bf16"
    assert QuantSpec.from_config({"quantization_config": {"quant_method": "awq"}}).method == "int4"

def test_bytes_for_includes_block_scale():
    q = QuantSpec.from_config(FP8_CFG)
    # 128*128 params -> 1 fp8 byte each + exactly one ue8m0 scale byte
    assert q.bytes_for(128 * 128, "fp8") == pytest.approx(128 * 128 + 1.0)

def test_bytes_for_fp4_expert():
    q = QuantSpec.from_config({})
    # MXFP4: 0.5 byte/param + one ue8m0 scale per 32 params
    assert q.bytes_for(32, "fp4") == pytest.approx(32 * 0.5 + 1.0)

def test_weight_stats_dual_scope():
    comps = [
        WeightComponent("embed", 100, "bf16", 200.0, active_params=100, fixed_dtype=True),
        WeightComponent("experts", 1000, "fp8", 1008.0, scale_bytes=8.0, active_params=100),
        WeightComponent("mtp", 50, "fp8", 50.0, active_params=50),
    ]
    s = WeightStats.build(comps, mtp_names=("mtp",), embed_params=100)
    assert s.total_params == 1150
    assert s.main_params == 1100
    assert s.total_bytes == pytest.approx(1258.0)
    assert s.scale_overhead_bytes == pytest.approx(8.0)
    assert s.active_incl_embed == 250
    assert s.active_excl_embed == 150
    assert s.bytes_with_quant("fp8") == pytest.approx(200 + 1000 + 8 + 50)  # embed stays bf16

def test_dtype_bytes_table():
    assert DTYPE_BYTES["fp8"] == 1.0 and DTYPE_BYTES["bf16"] == 2.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_quant.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'llmsim.model.quant'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/model/quant.py
from __future__ import annotations

import math
from dataclasses import dataclass

DTYPE_BYTES = {
    "bf16": 2.0, "fp16": 2.0, "fp32": 4.0,
    "fp8": 1.0, "int8": 1.0, "int4": 0.5, "fp4": 0.5,
}


@dataclass
class QuantSpec:
    method: str = "bf16"
    fmt: str = ""
    block: tuple[int, int] | None = None
    scale_bytes: float = 4.0
    expert_dtype: str | None = None
    excluded: tuple[str, ...] = ()

    @classmethod
    def from_config(cls, config: dict) -> "QuantSpec":
        q = config.get("quantization_config") or {}
        method = str(q.get("quant_method") or "none").lower()
        if method in ("awq", "gptq", "autoawq"):
            method = "int4"
        elif method in ("int8", "bitsandbytes", "smoothquant"):
            method = "int8"
        elif method in ("fp8", "fbgemm_fp8", "mxfp8"):
            method = "fp8"
        elif method in ("none", ""):
            method = "bf16"
        b = q.get("weight_block_size")
        block = (int(b[0]), int(b[1])) if b and len(b) == 2 else None
        scale_bytes = 1.0 if str(q.get("scale_fmt") or "").lower() == "ue8m0" else 4.0
        excluded = tuple(q.get("modules_to_not_convert") or q.get("ignored_layers") or ())
        expert = (config.get("expert_dtype") or q.get("expert_dtype") or "")
        expert_dtype = str(expert).lower() or None
        return cls(method=method, fmt=str(q.get("fmt") or "").lower(), block=block,
                   scale_bytes=scale_bytes, expert_dtype=expert_dtype, excluded=excluded)

    def bytes_for(self, params: int, dtype: str) -> float:
        if dtype == "fp4":
            base = params * 0.5
            return base + math.ceil(params / 32) * 1.0
        base = params * DTYPE_BYTES.get(dtype, 2.0)
        if self.block and dtype in ("fp8", "int8", "int4"):
            base += math.ceil(params / (self.block[0] * self.block[1])) * self.scale_bytes
        return base
```

```python
# src/llmsim/model/stats.py
from __future__ import annotations

from dataclasses import dataclass, field

from .quant import DTYPE_BYTES


@dataclass
class WeightComponent:
    name: str
    params: int
    dtype: str
    bytes: float
    scale_bytes: float = 0.0
    active_params: int = 0
    fixed_dtype: bool = False


@dataclass
class WeightStats:
    components: list[WeightComponent] = field(default_factory=list)
    total_params: int = 0
    main_params: int = 0
    total_bytes: float = 0.0
    scale_overhead_bytes: float = 0.0
    active_incl_embed: int = 0
    active_excl_embed: int = 0

    @classmethod
    def build(cls, components: list[WeightComponent], mtp_names: tuple[str, ...],
              embed_params: int) -> "WeightStats":
        total = sum(c.params for c in components)
        mtp = sum(c.params for c in components if c.name in mtp_names)
        active = sum(c.active_params for c in components)
        return cls(
            components=components,
            total_params=total,
            main_params=total - mtp,
            total_bytes=sum(c.bytes for c in components),
            scale_overhead_bytes=sum(c.scale_bytes for c in components),
            active_incl_embed=active,
            active_excl_embed=active - embed_params,
        )

    def bytes_with_quant(self, quant: str) -> float:
        total = 0.0
        for c in self.components:
            dt = c.dtype if c.fixed_dtype else quant
            total += c.params * DTYPE_BYTES.get(dt, 2.0) + c.scale_bytes
        return total
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_quant.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/model/quant.py src/llmsim/model/stats.py tests/test_quant.py
git commit -m "feat: add QuantSpec and WeightStats value objects"
```

---

### Task 2: Profile registry and generic profile (zero-regression migration)

**Files:**
- Create: `src/llmsim/model/profiles/__init__.py`
- Create: `src/llmsim/model/profiles/base.py`
- Create: `src/llmsim/model/profiles/generic.py`
- Test: `tests/test_profiles_generic.py`

**Interfaces:**
- Consumes: `QuantSpec`, `WeightStats`, `WeightComponent` from Task 1; `ModelMeta` from `metadata.py` (unchanged in this task).
- Produces: `get_profile(config: dict) -> ArchProfile`, `profile_for(meta: ModelMeta) -> ArchProfile`, `ArchProfile` ABC with `family`, `extract`, `count`, `active`, `kv_bytes_per_token`, `attention_flops`, `build_ops`, `infer_rules`; `GenericProfile` implementing prior formulas.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_profiles_generic.py
from llmsim.model.profiles import get_profile, profile_for
from llmsim.model.metadata import extract_model_meta, estimate_active_params, estimate_num_params
from llmsim.model.stats import WeightStats

LLAMA = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32,
    "num_key_value_heads": 8, "intermediate_size": 11008,
    "vocab_size": 32000, "max_position_embeddings": 4096, "head_dim": 128,
}

def test_generic_profile_selected():
    assert get_profile(LLAMA).family == "generic"

def test_generic_count_matches_legacy():
    meta = extract_model_meta(LLAMA)
    prof = profile_for(meta)
    assert isinstance(prof.count(meta), WeightStats)
    assert prof.count(meta).total_params == meta.n_params
    assert prof.active(meta, include_embed=True) == prof.count(meta).total_params

def test_generic_kv_cache_formula():
    meta = extract_model_meta(LLAMA)
    prof = profile_for(meta)
    assert prof.kv_bytes_per_token(meta, "bf16", tp=2, pp=1) == 2 * 32 * 4 * 128 * 2.0

def test_generic_moe_active_matches_legacy():
    cfg = dict(LLAMA)
    cfg.update({"num_local_experts": 8, "num_experts_per_tok": 2,
                "moe_intermediate_size": 1408, "num_shared_experts": 0})
    m = extract_model_meta(cfg)
    prof = profile_for(m)
    assert prof.count(m).total_params == estimate_num_params(m)
    assert prof.active(m, include_embed=True) == estimate_active_params(m)

def test_unknown_deepseek_variant_falls_back():
    cfg = dict(LLAMA, model_type="deepseek_v9")
    assert get_profile(cfg).family == "generic"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_profiles_generic.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'llmsim.model.profiles'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/model/profiles/base.py
from __future__ import annotations

from abc import ABC, abstractmethod

from ..stats import WeightStats


class ArchProfile(ABC):
    family: str = "generic"

    @abstractmethod
    def extract(self, config: dict) -> dict:
        """Return extra ModelMeta field values parsed from config."""

    @abstractmethod
    def count(self, meta) -> WeightStats:
        """Per-component parameter/dtype/byte accounting."""

    @abstractmethod
    def active(self, meta, include_embed: bool = True) -> int:
        """Parameters active for one token."""

    @abstractmethod
    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        """KV cache bytes per token per sequence (all layers)."""

    def attention_flops(self, meta, tokens: int, num_requests: int, calib: dict, tp: int) -> float:
        return meta.num_hidden_layers * 4 * num_requests * (tokens ** 2) * meta.head_dim / max(tp, 1)

    @abstractmethod
    def build_ops(self, meta, tp_size: int, expand: bool) -> list:
        """Operators for graph reconstruction."""

    def infer_rules(self) -> dict:
        return {}
```

```python
# src/llmsim/model/profiles/generic.py
from __future__ import annotations

from ..quant import DTYPE_BYTES
from ..stats import WeightComponent, WeightStats
from .base import ArchProfile


class GenericProfile(ArchProfile):
    family = "generic"

    def extract(self, config: dict) -> dict:
        return {}

    def count(self, meta) -> WeightStats:
        h = meta.hidden_size
        ih = meta.intermediate_size
        nh, nkv = meta.num_attention_heads, meta.num_key_value_heads
        kv_ratio = nkv / nh
        attn = h * (h + 2 * h * kv_ratio) + h * h
        mlp = 3 * h * ih
        active_mlp = mlp
        if meta.is_moe:
            mi = meta.moe_intermediate_size or ih
            ex = max(meta.num_experts or 1, 1)
            topk = max(1, min(meta.num_experts_per_tok or 1, ex))
            per_expert = 3 * h * mi
            mlp = per_expert * ex + h * ex
            active_mlp = per_expert * topk + h * ex
            if meta.num_shared_experts:
                shared = 3 * h * ih * meta.num_shared_experts
                mlp += shared
                active_mlp += shared
        per_layer = attn + mlp + 2 * h
        active_per_layer = attn + active_mlp + 2 * h
        embed = meta.vocab_size * h
        comps = [
            WeightComponent("embed", embed, "bf16", embed * DTYPE_BYTES["bf16"],
                            active_params=embed, fixed_dtype=True),
            WeightComponent("layers", per_layer * meta.num_hidden_layers, meta.dtype,
                            meta.quant.bytes_for(per_layer * meta.num_hidden_layers, meta.dtype),
                            active_params=active_per_layer * meta.num_hidden_layers),
            WeightComponent("lm_head", h, "bf16", h * DTYPE_BYTES["bf16"],
                            active_params=h, fixed_dtype=True),
        ]
        return WeightStats.build(comps, mtp_names=(), embed_params=embed)

    def active(self, meta, include_embed: bool = True) -> int:
        s = self.count(meta)
        return s.active_incl_embed if include_embed else s.active_excl_embed

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        nkv = meta.num_key_value_heads // tp
        return 2.0 * meta.num_hidden_layers * nkv * meta.head_dim * DTYPE_BYTES[dt] / max(pp, 1)

    def build_ops(self, meta, tp_size: int, expand: bool) -> list:
        from ...graph.builder import _base_ops, _moe_block_ops

        ops = list(_base_ops(meta, tp_size))
        if meta.is_moe:
            keep = [o for o in ops if o.op_type not in
                    ("up_proj", "gate_proj", "silu_mul", "down_proj")
                    and not (o.op_type == "residual_add" and o.attrs.get("mode") == "mlp")]
            ops = keep
            for op in _moe_block_ops(meta, tp_size):
                if op.name not in {o.name for o in ops}:
                    ops.append(op)
        return ops
```

```python
# src/llmsim/model/profiles/__init__.py
from __future__ import annotations

from .base import ArchProfile
from .generic import GenericProfile

_GENERIC = GenericProfile()


def get_profile(config: dict) -> ArchProfile:
    model_type = str(config.get("model_type") or "").lower()
    arch = str((config.get("architectures") or [""])[0]).lower()
    if model_type in ("deepseek_v3", "deepseek_v32", "deepseek_v4") or \
            arch.startswith("deepseekv3") or arch.startswith("deepseekv32") or \
            arch.startswith("deepseekv4"):
        from .deepseek import DeepSeekProfile
        return DeepSeekProfile.for_type(model_type or arch)
    return _GENERIC


def profile_for(meta) -> ArchProfile:
    model_type = str(getattr(meta, "model_type", "") or "").lower()
    arch = str(getattr(meta, "architecture", "") or "").lower()
    return get_profile({"model_type": model_type, "architectures": [arch]})
```

```python
# src/llmsim/model/profiles/deepseek.py  (placeholder-free stub replaced in Tasks 4-5)
from __future__ import annotations

from .generic import GenericProfile


class DeepSeekProfile(GenericProfile):
    family = "generic"

    @classmethod
    def for_type(cls, name: str) -> "DeepSeekProfile":
        return cls()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_profiles_generic.py tests/test_metadata.py -v`
Expected: PASS (8 tests total), proving migration is behavior-neutral.

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/model/profiles tests/test_profiles_generic.py
git commit -m "feat: add profile registry with generic default"
```

---

### Task 3: ModelMeta extension and profile dispatch

**Files:**
- Modify: `src/llmsim/model/metadata.py:1-140`
- Test: `tests/test_metadata.py`

**Interfaces:**
- Consumes: `QuantSpec`, `WeightStats` (Task 1), `get_profile` (Task 2).
- Produces: `ModelMeta.arch_family`, `ModelMeta.quant`, `ModelMeta.weight_stats`, DeepSeek extra fields; `estimate_num_params` / `estimate_active_params` delegate to profile.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_metadata.py
from llmsim.model.metadata import extract_model_meta, estimate_active_params

DEEPSEEK_V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280,
    "max_position_embeddings": 163840, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3,
    "num_nextn_predict_layers": 1, "kv_lora_rank": 512, "q_lora_rank": 1536,
    "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}

def test_meta_dispatches_deepseek_profile():
    m = extract_model_meta(DEEPSEEK_V3)
    assert m.arch_family == "deepseek_v3"
    assert m.quant.method == "fp8"
    assert m.kv_lora_rank == 512 and m.n_routed_experts == 256
    assert m.weight_stats.total_params > 0
    assert isinstance(m.n_params, int)
    assert estimate_active_params(m) == m.weight_stats.active_incl_embed

def test_legacy_estimate_unchanged():
    m = extract_model_meta(LLAMA)
    assert estimate_active_params(m) == estimate_num_params(m) and 5.5e9 < estimate_active_params(m) < 6.3e9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_metadata.py::test_meta_dispatches_deepseek_profile -v`
Expected: FAIL with `AttributeError: 'ModelMeta' object has no attribute 'arch_family'`

- [ ] **Step 3: Write minimal implementation**

Replace `src/llmsim/model/metadata.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .quant import DTYPE_BYTES, QuantSpec
from .stats import WeightStats


def _iget(cfg: dict, *keys, default=None):
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return default


@dataclass
class ModelMeta:
    architecture: str
    model_type: str
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    dtype: str = "bf16"
    num_experts: int | None = None
    num_experts_per_tok: int | None = None
    num_shared_experts: int = 0
    moe_intermediate_size: int | None = None
    n_params: int = 0
    config_path: str = ""
    arch_family: str = "generic"
    quant: QuantSpec = field(default_factory=QuantSpec)
    weight_stats: WeightStats | None = None
    kv_lora_rank: int | None = None
    q_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = None
    v_head_dim: int | None = None
    n_routed_experts: int | None = None
    first_k_dense_replace: int = 0
    num_nextn_predict_layers: int = 0
    index_topk: int | None = None
    index_n_heads: int | None = None
    index_head_dim: int | None = None
    layer_types: list[str] = field(default_factory=list)
    mlp_layer_types: list[str] = field(default_factory=list)
    compress_rates: dict[str, int] = field(default_factory=dict)
    hc_mult: int = 0
    hc_sinkhorn_iters: int = 0
    o_groups: int = 0
    o_lora_rank: int = 0
    sliding_window: int = 0
    expert_dtype: str | None = None
    quant_explicit: bool = False

    @property
    def is_moe(self) -> bool:
        return self.num_experts is not None and self.num_experts > 0


def dtype_from_config(config: dict) -> str:
    return QuantSpec.from_config(config).method if config.get("quantization_config") else _base_dtype(config)


def _base_dtype(config: dict) -> str:
    td = str(config.get("torch_dtype") or config.get("dtype") or "").lower()
    if td in ("float16", "fp16", "half"):
        return "fp16"
    if "32" in td:
        return "fp32"
    return "bf16"


def get_profile(config: dict):
    from .profiles import get_profile as _get
    return _get(config)


def profile_of(meta: "ModelMeta"):
    from .profiles import profile_for
    return profile_for(meta)


def extract_model_meta(config: dict, config_path: str = "") -> ModelMeta:
    required = {
        "num_hidden_layers": ("num_hidden_layers", "n_layer"),
        "hidden_size": ("hidden_size", "n_embd", "d_model"),
        "num_attention_heads": ("num_attention_heads", "n_head"),
        "vocab_size": ("vocab_size", "n_vocab"),
    }
    vals: dict[str, int] = {}
    for field_name, keys in required.items():
        v = _iget(config, *keys)
        if v is None:
            raise ValueError(f"missing required config key for '{field_name}': {keys}")
        vals[field_name] = int(v)

    hidden = vals["hidden_size"]
    heads = vals["num_attention_heads"]
    kv_heads = _iget(config, "num_key_value_heads", "n_head_kv")
    kv_heads = heads if kv_heads is None or int(kv_heads) <= 0 else int(kv_heads)
    head_dim = int(_iget(config, "head_dim", "kv_channels") or (hidden // heads))
    intermediate = int(_iget(config, "intermediate_size", "n_inner") or (hidden * 4))
    max_pos = int(_iget(config, "max_position_embeddings", "n_positions", "seq_length") or 2048)
    archs = config.get("architectures") or [config.get("model_type", "Unknown")]
    architecture = archs[0] if isinstance(archs, list) else str(archs)
    model_type = str(config.get("model_type", architecture.split("For")[0])).lower()

    n_experts = _iget(config, "num_local_experts", "moe_num_experts", "num_experts",
                      "moe_expert_count", "n_routed_experts")
    n_experts = int(n_experts) if n_experts not in (None, 0) else None
    n_pertok = _iget(config, "num_experts_per_tok", "moe_top_k", "top_k")
    n_pertok = int(n_pertok) if n_pertok not in (None, 0) else None
    moe_inter = _iget(config, "moe_intermediate_size", "moe_ffn_dim")
    moe_inter = int(moe_inter) if moe_inter else intermediate
    shared = int(_iget(config, "n_shared_experts", "num_shared_experts") or 0)

    profile = get_profile(config)
    extra: dict[str, Any] = profile.extract(config)
    quant = QuantSpec.from_config(config)
    meta = ModelMeta(
        architecture=architecture, model_type=model_type,
        num_hidden_layers=vals["num_hidden_layers"], hidden_size=hidden,
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
        intermediate_size=intermediate, vocab_size=vals["vocab_size"],
        max_position_embeddings=max_pos, dtype=quant.method if quant.method != "bf16" else _base_dtype(config),
        num_experts=n_experts, num_experts_per_tok=n_pertok,
        num_shared_experts=shared, moe_intermediate_size=moe_inter,
        config_path=config_path,
        arch_family=model_type if model_type.startswith("deepseek") else profile.family,
        quant=quant, expert_dtype=quant.expert_dtype,
        **extra,
    )
    meta.weight_stats = profile.count(meta)
    meta.n_params = int(meta.weight_stats.total_params)
    return meta


def estimate_num_params(meta: ModelMeta) -> int:
    return int(meta.weight_stats.total_params if meta.weight_stats
               else profile_of(meta).count(meta).total_params)


def estimate_active_params(meta: ModelMeta) -> int:
    return int(meta.weight_stats.active_incl_embed if meta.weight_stats
               else profile_of(meta).active(meta, include_embed=True))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest -v`
Expected: PASS (all existing tests plus new ones). Note `tests/test_metadata.py::test_params_dense_sanity` and MoE tests must still pass unchanged.

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/model/metadata.py tests/test_metadata.py
git commit -m "feat: extend ModelMeta with arch family and weight stats"
```

---

### Task 4: DeepSeek V3/R1 profile

**Files:**
- Modify: `src/llmsim/model/profiles/deepseek.py`
- Test: `tests/test_deepseek_v3.py`

**Interfaces:**
- Consumes: `ArchProfile`, `WeightStats`, `QuantSpec` from earlier tasks.
- Produces: `DeepSeekProfile.for_type("deepseek_v3")`, `V3Profile` with `extract/count/active/kv_bytes_per_token/build_ops`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_deepseek_v3.py
import pytest
from llmsim.model.metadata import extract_model_meta, estimate_active_params, estimate_num_params
from llmsim.model.profiles import get_profile

V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3, "num_nextn_predict_layers": 1,
    "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64, "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}

def test_v3_profile_selected():
    assert get_profile(V3).family == "deepseek_v3"

def test_v3_total_and_active_match_official():
    m = extract_model_meta(V3)
    assert estimate_num_params(m) == pytest.approx(682.6e9, rel=0.001)
    assert m.weight_stats.main_params == pytest.approx(671.0e9, rel=0.001)
    assert m.weight_stats.total_params == pytest.approx(682.6e9, rel=0.001)
    assert m.weight_stats.total_params > m.weight_stats.main_params
    assert m.weight_stats.active_excl_embed == pytest.approx(36.6e9, rel=0.01)
    assert m.weight_stats.active_incl_embed == pytest.approx(37.6e9, rel=0.01)

def test_v3_components_named():
    m = extract_model_meta(V3)
    names = {c.name for c in m.weight_stats.components}
    assert {"embed", "mla", "dense_ffn", "routed_experts", "router", "mtp",
            "lm_head"}.issubset(names)

def test_v3_fp8_weight_smaller_than_bf16():
    m = extract_model_meta(V3)
    assert m.weight_stats.bytes_with_quant("fp8") < m.weight_stats.bytes_with_quant("bf16")

def test_v3_kv_cache_uses_latent():
    m = extract_model_meta(V3)
    prof = get_profile(V3)
    expect = (512 + 64) * 61 * 1.0  # kv_lora + rope, fp8, per token
    assert prof.kv_bytes_per_token(m, "fp8", tp=1, pp=1) == pytest.approx(expect)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_deepseek_v3.py -v`
Expected: FAIL (`test_v3_profile_selected` returns generic profile)

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/model/profiles/deepseek.py
from __future__ import annotations

from ..quant import DTYPE_BYTES
from ..stats import WeightComponent, WeightStats
from .base import ArchProfile

_V3_TYPES = {"deepseek_v3"}
_V32_TYPES = {"deepseek_v32"}
_V4_TYPES = {"deepseek_v4"}


class DeepSeekProfile(ArchProfile):
    family = "generic"

    @classmethod
    def for_type(cls, name: str) -> "DeepSeekProfile":
        n = name.lower()
        if n in _V32_TYPES or "deepseekv32" in n:
            return V32Profile()
        if n in _V4_TYPES or "deepseekv4" in n:
            return V4Profile()
        return V3Profile()

    def extract(self, config: dict) -> dict:
        return {
            "kv_lora_rank": _int(config, "kv_lora_rank"),
            "q_lora_rank": _int(config, "q_lora_rank"),
            "qk_nope_head_dim": _int(config, "qk_nope_head_dim"),
            "qk_rope_head_dim": _int(config, "qk_rope_head_dim"),
            "v_head_dim": _int(config, "v_head_dim"),
            "n_routed_experts": _int(config, "n_routed_experts", "num_experts"),
            "first_k_dense_replace": _int(config, "first_k_dense_replace", default=0),
            "num_nextn_predict_layers": _int(config, "num_nextn_predict_layers", default=0),
            "index_topk": _int(config, "index_topk"),
            "index_n_heads": _int(config, "index_n_heads"),
            "index_head_dim": _int(config, "index_head_dim"),
            "hc_mult": _int(config, "hc_mult", default=0),
            "o_groups": _int(config, "o_groups", default=0),
            "o_lora_rank": _int(config, "o_lora_rank", default=0),
            "sliding_window": _int(config, "sliding_window", default=0),
            "layer_types": list(config.get("layer_types") or []),
            "mlp_layer_types": list(config.get("mlp_layer_types") or []),
            "compress_rates": dict(config.get("compress_rates") or {}),
            "hc_sinkhorn_iters": _int(config, "hc_sinkhorn_iters", default=0),
        }

    def mla_params(self, meta) -> int:
        h = meta.hidden_size
        ql = meta.q_lora_rank or 0
        kl = meta.kv_lora_rank or 0
        qn = meta.qk_nope_head_dim or 0
        qr = meta.qk_rope_head_dim or 0
        vd = meta.v_head_dim or 0
        nh = meta.num_attention_heads
        return (h * ql + ql * nh * (qn + qr)
                + h * (kl + qr) + kl * nh * (qn + vd)
                + h * nh * vd + 2 * h + ql + kl)

    def moe_params(self, meta, *, routed_active: int | None = None,
                   include_router: bool = True):
        h = meta.hidden_size
        mi = meta.moe_intermediate_size or meta.intermediate_size
        ex = meta.n_routed_experts or meta.num_experts or 0
        shared = meta.num_shared_experts or 0
        per_expert = 3 * h * mi
        router = h * ex if include_router else 0
        total = (ex + shared) * per_expert + router
        active_k = routed_active if routed_active is not None else (meta.num_experts_per_tok or 1)
        active = (active_k + shared) * per_expert + router
        return total, active

    def count(self, meta) -> WeightStats:
        h, L = meta.hidden_size, meta.num_hidden_layers
        embed = meta.vocab_size * h
        n_dense = min(meta.first_k_dense_replace, L)
        n_sparse = L - n_dense
        mla = self.mla_params(meta)
        dense = 3 * h * meta.intermediate_size
        routed_total, routed_active = self.moe_params(meta)
        router = h * (meta.n_routed_experts or 0)
        q = meta.quant
        comps = [
            WeightComponent("embed", embed, "bf16", embed * DTYPE_BYTES["bf16"],
                            active_params=embed, fixed_dtype=True),
            WeightComponent("mla", mla * L, q.method, q.bytes_for(mla * L, q.method),
                            active_params=mla * L),
            WeightComponent("dense_ffn", dense * n_dense, q.method,
                            q.bytes_for(dense * n_dense, q.method),
                            active_params=dense * n_dense),
            WeightComponent("routed_experts", routed_total * n_sparse, q.method,
                            q.bytes_for(routed_total * n_sparse, q.method),
                            active_params=routed_active * n_sparse,
                            scale_bytes=q.bytes_for(routed_total * n_sparse, q.method)
                            - routed_total * n_sparse * DTYPE_BYTES[q.method]),
            WeightComponent("router", router * n_sparse, "bf16",
                            router * n_sparse * DTYPE_BYTES["bf16"],
                            active_params=router * n_sparse, fixed_dtype=True),
        ]
        if meta.num_nextn_predict_layers:
            mtp_each = mla + routed_total + 2 * h + 2 * h
            d = meta.num_nextn_predict_layers
            comps.append(WeightComponent(
                "mtp", mtp_each * d, q.method, q.bytes_for(mtp_each * d, q.method),
                active_params=0,
                scale_bytes=q.bytes_for(mtp_each * d, q.method)
                - mtp_each * d * DTYPE_BYTES[q.method]))
        comps.append(WeightComponent(
            "lm_head", embed, "bf16", embed * DTYPE_BYTES["bf16"],
            active_params=embed, fixed_dtype=True))
        return WeightStats.build(comps, mtp_names=("mtp",), embed_params=embed)

    def active(self, meta, include_embed: bool = True) -> int:
        s = self.count(meta)
        return s.active_incl_embed if include_embed else s.active_excl_embed

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        kl = meta.kv_lora_rank or 0
        qr = meta.qk_rope_head_dim or 0
        return (kl + qr) * meta.num_hidden_layers * DTYPE_BYTES[dt] / max(pp, 1)

    def build_ops(self, meta, tp_size: int, expand: bool) -> list:
        from ...graph.ir import Operator

        h = meta.hidden_size
        ops = [
            Operator("embed", "embedding", ["input_ids"], ["x_embed"],
                     attrs={"vocab": meta.vocab_size, "hidden": h}, layer="embed"),
        ]
        stream = "x_embed"
        count = meta.num_hidden_layers if expand else 1
        for li in range(count):
            suffix = f"_l{li}" if expand else ""
            layer = f"layer{li}" if expand else "layer0"
            t = lambda name: f"{name}{suffix}"
            layer_ops = [
                Operator(f"norm_pre{suffix}", "rmsnorm", [stream], [t("x_pre")],
                         attrs={"hidden": h, "tp": None}, layer=layer),
                Operator(f"mla_q_a{suffix}", "mla_q_a", [t("x_pre")], [t("q_latent")],
                         attrs={"dim": meta.q_lora_rank, "tp": None}, layer=layer),
                Operator(f"mla_q_b{suffix}", "mla_q_b", [t("q_latent")], [t("q")],
                         attrs={"tp": "column", "heads_per_card": meta.num_attention_heads // tp_size,
                                "nope": meta.qk_nope_head_dim, "rope": meta.qk_rope_head_dim},
                         layer=layer),
                Operator(f"mla_kv_a{suffix}", "mla_kv_a", [t("x_pre")], [t("kv_latent")],
                         attrs={"dim": (meta.kv_lora_rank or 0) + (meta.qk_rope_head_dim or 0),
                                "tp": None}, layer=layer),
                Operator(f"mla_kv_b{suffix}", "mla_kv_b", [t("kv_latent")], [t("k"), t("v")],
                         attrs={"tp": "kv_heads", "kv_lora": meta.kv_lora_rank,
                                "nope": meta.qk_nope_head_dim, "v_dim": meta.v_head_dim},
                         layer=layer),
                Operator(f"attn_mla{suffix}", "attn_mla", [t("q"), t("k"), t("v")], [t("ctx")],
                         attrs={"tp": "kv_heads"}, layer=layer),
                Operator(f"mla_o_proj{suffix}", "mla_o_proj", [t("ctx")], [t("attn_out")],
                         attrs={"tp": "row", "dim": h}, layer=layer),
                Operator(f"attn_residual{suffix}", "residual_add", [t("attn_out"), t("x_pre")],
                         [t("x_post")], attrs={"mode": "attn"}, layer=layer),
                Operator(f"moe_router{suffix}", "moe_router", [t("x_post")], [t("routing")],
                         attrs={"num_experts": meta.n_routed_experts or 0,
                                "num_experts_per_tok": meta.num_experts_per_tok or 1},
                         layer=layer),
                Operator(f"moe_experts{suffix}", "moe_experts", [t("x_post"), t("routing")],
                         [t("expert_out")],
                         attrs={"intermediate": meta.moe_intermediate_size,
                                "num_experts_per_card": (meta.n_routed_experts or 0) // tp_size},
                         layer=layer),
                Operator(f"moe_residual{suffix}", "residual_add", [t("expert_out"), t("x_post")],
                         [t("y_mlp")], attrs={"mode": "mlp"}, layer=layer),
            ]
            for op in layer_ops:
                op.attrs["num_layers"] = meta.num_hidden_layers
            ops.extend(layer_ops)
            stream = t("y_mlp")
        ops.append(Operator("norm_final", "rmsnorm", [stream], ["y_n"],
                            attrs={"hidden": h, "tp": None}, layer="lm_head"))
        ops.append(Operator("lm_head", "lm_head", ["y_n"], ["logits"],
                            attrs={"vocab": meta.vocab_size, "hidden": h, "tp": "column",
                                   "out_dim_per_card": meta.vocab_size // tp_size},
                            layer="lm_head"))
        return ops


class V3Profile(DeepSeekProfile):
    family = "deepseek_v3"


class V32Profile(V3Profile):
    family = "deepseek_v32"


class V4Profile(V3Profile):
    family = "deepseek_v4"


def _int(cfg: dict, *keys, default=None):
    for k in keys:
        if cfg.get(k) is not None:
            return int(cfg[k])
    return default
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_deepseek_v3.py -v`
Expected: PASS (5 tests). Check numbers: MLA per layer 187,121,664 × 61 = 11,414,421,504; dense FFN 396,361,728 × 3; MoE 11,320,164,608 × 58; embed+lm_head 2×926,679,040; plus MTP ≈11.42B gives ≈682.6B total and ≈671.0B main; active excl embed ≈36.6B.

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/model/profiles/deepseek.py tests/test_deepseek_v3.py
git commit -m "feat: add DeepSeek V3/R1 profile with MLA and MoE accounting"
```

---

### Task 5: DeepSeek V3.2 indexer and V4 hybrid attention + compressor + mHC

**Files:**
- Modify: `src/llmsim/model/profiles/deepseek.py`
- Test: `tests/test_deepseek_v4.py`

**Interfaces:**
- Consumes: `V3Profile` from Task 4.
- Produces: `V32Profile.count/kv_bytes_per_token`, `V4Profile.count/kv_bytes_per_token` overriding V3; `V4Profile` default `layer_types` / `mlp_layer_types` schedules and compressor component accounting.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_deepseek_v4.py
import pytest
from llmsim.model.metadata import extract_model_meta, estimate_num_params
from llmsim.model.profiles import get_profile

V32 = {
    "architectures": ["DeepseekV32ForCausalLM"], "model_type": "deepseek_v32",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3, "num_nextn_predict_layers": 1,
    "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64, "v_head_dim": 128,
    "index_topk": 2048, "index_n_heads": 64, "index_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}

V4 = {
    "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
    "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
    "num_experts_per_tok": 6, "num_nextn_predict_layers": 1,
    "q_lora_rank": 1536, "index_topk": 512, "index_n_heads": 64,
    "index_head_dim": 128, "o_groups": 16, "o_lora_rank": 1024,
    "hc_mult": 4, "hc_sinkhorn_iters": 20, "sliding_window": 128,
    "compress_rates": {"compressed_sparse_attention": 4,
                       "heavily_compressed_attention": 128},
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
    "expert_dtype": "fp4",
}

def test_v32_adds_indexer_component():
    m = extract_model_meta(V32)
    assert m.arch_family == "deepseek_v32"
    assert any(c.name == "indexer" for c in m.weight_stats.components)
    prof = get_profile(V32)
    assert prof.kv_bytes_per_token(m, "fp8", 1, 1) == pytest.approx(
        (512 + 64 + 128) * 61 * 1.0)
    assert prof.kv_bytes_per_token(m, "fp8", 1, 2) == pytest.approx(
        (512 + 64 + 128) * 61 * 1.0 / 2)

def test_v4_profile_and_scale():
    m = extract_model_meta(V4)
    assert m.arch_family == "deepseek_v4"
    assert m.expert_dtype == "fp4"
    assert estimate_num_params(m) == pytest.approx(1.6e12, rel=0.05)
    assert m.weight_stats.active_excl_embed == pytest.approx(49e9, rel=0.03)

def test_v4_has_compressor_and_mhc():
    m = extract_model_meta(V4)
    names = {c.name for c in m.weight_stats.components}
    assert {"compressor_csa", "compressor_hca", "mhc", "experts_fp4"}.issubset(names)
    assert any(c.name == "mtp" and c.scale_bytes > 0 for c in m.weight_stats.components)

def test_v4_default_layer_schedule():
    m = extract_model_meta(V4)
    assert m.layer_types[0] == "sliding_attention"
    assert m.layer_types[1] == "sliding_attention"
    assert "compressed_sparse_attention" in m.layer_types
    assert "heavily_compressed_attention" in m.layer_types
    assert m.mlp_layer_types[:3] == ["hash_moe"] * 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_deepseek_v4.py -v`
Expected: FAIL on `test_v32_adds_indexer_component` (no indexer component).

- [ ] **Step 3: Write minimal implementation**

First update `DeepSeekProfile.moe_params` in `src/llmsim/model/profiles/deepseek.py` to allow excluding router weights, because V4's 384-expert router would otherwise dominate both total and active params:

```python
    def moe_params(self, meta, *, routed_active: int | None = None,
                   include_router: bool = True):
        h = meta.hidden_size
        mi = meta.moe_intermediate_size or meta.intermediate_size
        ex = meta.n_routed_experts or meta.num_experts or 0
        shared = meta.num_shared_experts or 0
        per_expert = 3 * h * mi
        router = h * ex if include_router else 0
        total = (ex + shared) * per_expert + router
        active_k = routed_active if routed_active is not None else (meta.num_experts_per_tok or 1)
        active = (active_k + shared) * per_expert + router
        return total, active
```

Then add to `src/llmsim/model/profiles/deepseek.py` inside `V32Profile`:

```python
class V32Profile(V3Profile):
    family = "deepseek_v32"

    def count(self, meta) -> WeightStats:
        s = super().count(meta)
        h = meta.hidden_size
        ql = meta.q_lora_rank or 0
        ni = meta.index_n_heads or 0
        ci = meta.index_head_dim or 0
        L = meta.num_hidden_layers
        wq = ql * ni * ci
        wp = h * ni
        comp = 2 * h * ci + 4 * ci + ci
        each = wq + wp + comp
        compn = WeightComponent(
            "indexer", each * L, "bf16", each * L * DTYPE_BYTES["bf16"],
            active_params=each * L, fixed_dtype=True)
        comps = s.components + [compn]
        s.components = comps
        s.total_params += compn.params
        s.total_bytes += compn.bytes
        s.active_incl_embed += compn.active_params
        s.active_excl_embed += compn.active_params
        return s

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        base = super().kv_bytes_per_token(meta, dt, tp, pp)
        return base + (meta.index_head_dim or 0) * meta.num_hidden_layers * DTYPE_BYTES[dt] / max(pp, 1)
```

Replace `V4Profile` with:

```python
class V4Profile(V3Profile):
    family = "deepseek_v4"

    def extract(self, config: dict) -> dict:
        d = super().extract(config)
        d["compress_rates"] = {
            "compressed_sparse_attention": int(
                (config.get("compress_rates") or {}).get("compressed_sparse_attention", 4)),
            "heavily_compressed_attention": int(
                (config.get("compress_rates") or {}).get("heavily_compressed_attention", 128)),
        }
        d["hc_sinkhorn_iters"] = _int(config, "hc_sinkhorn_iters", default=20)
        L = _int(config, "num_hidden_layers", default=0) or 0
        layers = list(config.get("layer_types") or [])
        if len(layers) != L:
            layers = ["sliding_attention"] * min(2, L)
            while len(layers) < L:
                layers.append("compressed_sparse_attention")
                if len(layers) < L:
                    layers.append("heavily_compressed_attention")
        mlp = list(config.get("mlp_layer_types") or [])
        if len(mlp) != L:
            mlp = ["hash_moe"] * min(3, L) + ["moe"] * max(0, L - 3)
        d["layer_types"] = layers[:L]
        d["mlp_layer_types"] = mlp[:L]
        return d

    def _schedules(self, meta):
        L = meta.num_hidden_layers
        layers = list(meta.layer_types)
        if not layers:
            layers = ["sliding_attention"] * min(2, L)
            while len(layers) < L:
                layers.append("compressed_sparse_attention")
                if len(layers) < L:
                    layers.append("heavily_compressed_attention")
            layers = layers[:L]
        mlp = list(meta.mlp_layer_types)
        if not mlp:
            mlp = ["hash_moe"] * min(3, L) + ["moe"] * max(0, L - 3)
        return layers, mlp

    def _attention_params(self, meta) -> int:
        h = meta.hidden_size
        nl = meta.num_attention_heads
        hd = meta.head_dim
        ql = meta.q_lora_rank or 0
        og = meta.o_groups or 1
        ol = meta.o_lora_rank or 0
        return (h * ql + ql * nl * hd + h * hd
                + (nl * hd // og) * (og * ol) + (og * ol) * h
                + ql + hd + nl)

    def _compressor_params(self, meta, layer_type: str) -> int:
        h, hd = meta.hidden_size, meta.head_dim
        if layer_type == "sliding_attention":
            return 0
        if layer_type == "compressed_sparse_attention":
            r = meta.compress_rates.get("compressed_sparse_attention", 4)
            coff = 2
            base = 2 * h * coff * hd + r * coff * hd + hd
            ni, ci = meta.index_n_heads or 0, meta.index_head_dim or 0
            indexer = ((meta.q_lora_rank or 0) * ni * ci + h * ni
                       + 2 * h * coff * ci + r * coff * ci + ci)
            return base + indexer
        r = meta.compress_rates.get("heavily_compressed_attention", 128)
        return 2 * h * hd + r * hd + hd

    def count(self, meta) -> WeightStats:
        h, L = meta.hidden_size, meta.num_hidden_layers
        embed = meta.vocab_size * h
        layers, _ = self._schedules(meta)
        q = meta.quant
        n_csa = layers.count("compressed_sparse_attention")
        n_hca = layers.count("heavily_compressed_attention")
        comp_csa = sum(self._compressor_params(meta, t) for t in layers
                       if t == "compressed_sparse_attention")
        comp_hca = sum(self._compressor_params(meta, t) for t in layers
                       if t == "heavily_compressed_attention")
        attn = self._attention_params(meta) * L
        mhc_each = (2 + (meta.hc_mult or 1)) * (meta.hc_mult or 1) * (
            (meta.hc_mult or 1) * h) + (2 + (meta.hc_mult or 1)) * (meta.hc_mult or 1) + 3
        mhc = mhc_each * 2 * L + (meta.hc_mult or 1) * (meta.hc_mult or 1) * h
        routed_total, routed_active = self.moe_params(meta, include_router=False)
        experts = routed_total * L
        expert_dtype = "fp4" if q.expert_dtype == "fp4" else q.method
        comps = [
            WeightComponent("embed", embed, "bf16", embed * DTYPE_BYTES["bf16"],
                            active_params=embed, fixed_dtype=True),
            WeightComponent("attention", attn, q.method, q.bytes_for(attn, q.method),
                            active_params=attn),
            WeightComponent("mhc", mhc, "bf16", mhc * DTYPE_BYTES["bf16"],
                            active_params=mhc, fixed_dtype=True),
            WeightComponent("compressor_csa", comp_csa, "bf16",
                            comp_csa * DTYPE_BYTES["bf16"], active_params=comp_csa,
                            fixed_dtype=True),
            WeightComponent("compressor_hca", comp_hca, "bf16",
                            comp_hca * DTYPE_BYTES["bf16"], active_params=comp_hca,
                            fixed_dtype=True),
            WeightComponent("experts_fp4", experts, expert_dtype,
                            q.bytes_for(experts, expert_dtype),
                            active_params=routed_active * L,
                            scale_bytes=q.bytes_for(experts, expert_dtype)
                            - experts * DTYPE_BYTES[expert_dtype]),
        ]
        if meta.num_nextn_predict_layers:
            d = meta.num_nextn_predict_layers
            mtp_each = self._attention_params(meta) + routed_total + 2 * h
            comps.append(WeightComponent(
                "mtp", mtp_each * d, q.method, q.bytes_for(mtp_each * d, q.method),
                active_params=0,
                scale_bytes=q.bytes_for(mtp_each * d, q.method)
                - mtp_each * d * DTYPE_BYTES[q.method]))
        comps.append(WeightComponent("lm_head", embed, "bf16", embed * DTYPE_BYTES["bf16"],
                                     active_params=embed, fixed_dtype=True))
        return WeightStats.build(comps, mtp_names=("mtp",), embed_params=embed)

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        layers, _ = self._schedules(meta)
        hd = meta.head_dim
        total = 0.0
        for lt in layers:
            total += hd
            if lt == "compressed_sparse_attention":
                total += hd / meta.compress_rates["compressed_sparse_attention"]
                total += (meta.index_head_dim or 0) / meta.compress_rates["compressed_sparse_attention"]
            elif lt == "heavily_compressed_attention":
                total += hd / meta.compress_rates["heavily_compressed_attention"]
        return total * DTYPE_BYTES[dt] / max(pp, 1)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_deepseek_v4.py -v`
Expected: PASS (4 tests). If V4 total lands outside `1.6e12 ±5%`, verify `compress_rates` and `o_groups` were parsed and that expert dtype is fp4 (0.53125 B/param).

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/model/profiles/deepseek.py tests/test_deepseek_v4.py
git commit -m "feat: add DeepSeek V3.2 indexer and V4 hybrid attention accounting"
```

---

### Task 6: Graph builder dispatch and DeepSeek operator templates

**Files:**
- Modify: `src/llmsim/graph/builder.py:78-137`
- Modify: `src/llmsim/model/profiles/base.py` (add `build_graph` helper)
- Test: `tests/test_builder.py`

**Interfaces:**
- Consumes: `profile.build_ops(meta, tp_size, expand)` from Tasks 4–5; `Graph`, `Operator`, `TensorSpec` from `graph/ir.py`.
- Produces: `build_graph(meta, tp_size=1, expand=False)` unchanged signature but now profile-dispatched; DeepSeek graphs with `graph.certainty="template"` and V4 `layer_types` attrs.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_builder.py
from llmsim.model.metadata import extract_model_meta
from llmsim.graph.builder import build_graph

DEEPSEEK_V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3,
    "num_nextn_predict_layers": 1, "kv_lora_rank": 512, "q_lora_rank": 1536,
    "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}

def test_deepseek_graph_uses_mla_ops():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m)
    types = {o.op_type for o in g.operators}
    assert {"mla_q_a", "mla_q_b", "mla_kv_a", "mla_kv_b", "attn_mla",
            "moe_router", "moe_experts"}.issubset(types)
    assert "qkv_proj" not in types

def test_deepseek_graph_expand_counts_layers():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m, expand=True)
    assert sum(1 for o in g.operators if o.op_type == "mla_q_a") == m.num_hidden_layers

def test_deepseek_v4_graph_uses_compressor_ops():
    v4 = {
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "num_hidden_layers": 4, "hidden_size": 7168, "num_attention_heads": 128,
        "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
        "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
        "num_experts_per_tok": 6, "q_lora_rank": 1536, "index_topk": 512,
        "index_n_heads": 64, "index_head_dim": 128, "o_groups": 16,
        "o_lora_rank": 1024, "hc_mult": 4, "compress_rates": {
            "compressed_sparse_attention": 4, "heavily_compressed_attention": 128},
    }
    m = extract_model_meta(v4)
    g = build_graph(m)
    types = {o.op_type for o in g.operators}
    assert {"compressor_csa", "compressor_hca", "indexer_topk", "sparse_attn",
            "hc_expand", "hc_collapse", "hash_moe_router"}.issubset(types)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_builder.py -k deepseek -v`
Expected: FAIL (`qkv_proj` still present).

- [ ] **Step 3: Write minimal implementation**

In `src/llmsim/model/profiles/base.py`, add:

```python
    def build_graph(self, meta, tp_size: int, expand: bool):
        from ...graph.ir import Graph, Operator, TensorSpec

        g = Graph(meta=meta, tp_size=tp_size, expanded=expand,
                  num_layers=meta.num_hidden_layers)
        g.add_tensor(TensorSpec("input_ids", dtype="int64"))
        ops = self.build_ops(meta, tp_size, expand)
        for op in ops:
            g.add_operator(op)
        if not any(o.name == "norm_final" for o in ops):
            g.add_operator(Operator("norm_final", "rmsnorm", [ops[-1].outputs[0]], ["y_n"],
                                    attrs={"hidden": meta.hidden_size}))
        return g
```

Replace `build_graph` in `src/llmsim/graph/builder.py` with:

```python
from __future__ import annotations

from .ir import Graph, Operator, TensorSpec
from ..model.metadata import ModelMeta, profile_of


def build_graph(meta: ModelMeta, *, tp_size: int = 1, expand: bool = False) -> Graph:
    profile = profile_of(meta)
    if profile.family != "generic":
        return profile.build_graph(meta, tp_size, expand)

    g = Graph(meta=meta, tp_size=tp_size, expanded=expand,
              num_layers=meta.num_hidden_layers)
    g.add_tensor(TensorSpec("input_ids", dtype="int64"))
    for op in _base_ops(meta, tp_size):
        g.add_operator(op)
    if meta.is_moe:
        keep = [o for o in g.operators
                if o.op_type not in ("up_proj", "gate_proj", "silu_mul", "down_proj")
                and not (o.op_type == "residual_add" and o.attrs.get("mode") == "mlp")]
        g.operators = keep
        for op in _moe_block_ops(meta, tp_size):
            if op.name not in {o.name for o in g.operators}:
                g.operators.append(op)
    tail_stream = "y_mlp"
    if expand:
        n_layers = meta.num_hidden_layers
        layer_tpl = [o for o in g.operators if o.layer == "layer0"]
        index = next(i for i, o in enumerate(g.operators) if o.layer == "layer0")
        g.operators = [o for o in g.operators
                       if o.layer != "layer0" and not (o.layer == "embed" and o.name == "norm_pre")]
        new_ops = []
        stream = "x_embed"
        for li in range(n_layers):
            npre = Operator(name=f"norm_pre{li}", op_type="rmsnorm",
                            inputs=[stream], outputs=[f"x_pre_l{li}"],
                            attrs={"hidden": meta.hidden_size, "tp": None},
                            layer=f"layer{li}", certainty="template")
            npre.attrs["num_layers"] = n_layers
            new_ops.append(npre)
            for op in layer_tpl:
                in_t = [("x_pre_l{}".format(li) if t == "x_pre" else f"{t}_l{li}")
                        for t in op.inputs]
                out_t = [f"{t}_l{li}" for t in op.outputs]
                nop = Operator(name=op.name.replace("layer0", f"layer{li}"),
                               op_type=op.op_type, inputs=in_t, outputs=out_t,
                               attrs=dict(op.attrs), layer=f"layer{li}",
                               certainty=op.certainty)
                nop.attrs["num_layers"] = n_layers
                new_ops.append(nop)
            stream = f"y_mlp_l{li}"
        tail_stream = stream
        g.operators[index:index] = new_ops
    g.add_operator(Operator("norm_final", "rmsnorm", [tail_stream], ["y_n"],
                            attrs={"hidden": meta.hidden_size, "tp": None}, layer="lm_head"))
    g.add_operator(Operator("lm_head", "lm_head", ["y_n"], ["logits"],
                            attrs={"vocab": meta.vocab_size, "hidden": meta.hidden_size,
                                   "tp": "column", "out_dim_per_card": meta.vocab_size // tp_size},
                            layer="lm_head"))
    g.add_operator(Operator("softmax", "softmax", ["logits"], ["probs"], layer="lm_head"))
    for op in g.operators:
        if op.layer == "layer0" and not expand:
            op.attrs["num_layers"] = meta.num_hidden_layers
    return g
```

Add this `V4Profile.build_ops` override to `src/llmsim/model/profiles/deepseek.py` so V4 graphs expose compressor/indexer/hybrid-attention/mHC operators:

```python
    def build_ops(self, meta, tp_size: int, expand: bool) -> list:
        from ...graph.ir import Operator

        h = meta.hidden_size
        hd = meta.head_dim
        layers, mlps = self._schedules(meta)
        ops = [Operator("embed", "embedding", ["input_ids"], ["x_embed"],
                        attrs={"vocab": meta.vocab_size, "hidden": h}, layer="embed")]
        stream = "x_embed"
        seen = set()
        for li, lt in enumerate(layers):
            if not expand and lt in seen:
                continue
            seen.add(lt)
            suffix = f"_l{li}" if expand else f"_{lt}"
            layer = f"layer{li}" if expand else "layer0"
            mlp_type = mlps[li] if li < len(mlps) else "moe"
            t = lambda name: f"{name}{suffix}"
            layer_ops = [
                Operator(f"norm_pre{suffix}", "rmsnorm", [stream], [t("x_pre")],
                         attrs={"hidden": h, "tp": None}, layer=layer),
                Operator(f"hc_expand{suffix}", "hc_expand", [t("x_pre"), t("x_pre")],
                         [t("hc_states")],
                         attrs={"hc_mult": meta.hc_mult or 1, "hidden": h}, layer=layer),
            ]
            if lt == "sliding_attention":
                layer_ops.extend([
                    Operator(f"qkv_proj{suffix}", "qkv_proj", [t("hc_states")], [t("qkv")],
                             attrs={"hidden": h, "head_dim": hd, "tp": "column",
                                    "out_dim_per_card": (meta.num_attention_heads
                                                         + 2 * meta.num_key_value_heads) * hd // tp_size},
                             layer=layer),
                    Operator(f"attn{suffix}", "attn", [t("qkv")], [t("ctx")],
                             attrs={"head_dim": hd, "tp": "kv_heads"}, layer=layer),
                    Operator(f"o_proj{suffix}", "o_proj", [t("ctx")], [t("attn_out")],
                             attrs={"hidden": h, "tp": "row"}, layer=layer),
                ])
            else:
                r = meta.compress_rates.get(lt, 4 if lt == "compressed_sparse_attention" else 128)
                op_type = "compressor_csa" if lt == "compressed_sparse_attention" else "compressor_hca"
                layer_ops.extend([
                    Operator(f"{op_type}{suffix}", op_type, [t("hc_states")], [t("csum")],
                             attrs={"ratio": r, "head_dim": hd}, layer=layer),
                    Operator(f"indexer_q{suffix}", "indexer_q", [t("hc_states")], [t("iq")],
                             attrs={"heads": meta.index_n_heads or 0,
                                    "head_dim": meta.index_head_dim or 0}, layer=layer),
                    Operator(f"indexer_k{suffix}", "indexer_k", [t("csum")], [t("ik")],
                             attrs={"heads": meta.index_n_heads or 0,
                                    "head_dim": meta.index_head_dim or 0}, layer=layer),
                    Operator(f"indexer_score{suffix}", "indexer_score", [t("iq"), t("ik")],
                             [t("scores")], attrs={"topk": meta.index_topk or 0}, layer=layer),
                    Operator(f"indexer_topk{suffix}", "indexer_topk", [t("scores"), t("csum")],
                             [t("sel")], attrs={"topk": meta.index_topk or 0}, layer=layer),
                    Operator(f"sparse_attn{suffix}", "sparse_attn", [t("hc_states"), t("csum"), t("sel")],
                             [t("ctx")], attrs={"head_dim": hd, "ratio": r}, layer=layer),
                    Operator(f"grouped_o_a{suffix}", "grouped_o_a", [t("ctx")], [t("o_latent")],
                             attrs={"out_dim": meta.o_lora_rank or 0,
                                    "groups": meta.o_groups or 1}, layer=layer),
                    Operator(f"o_b{suffix}", "o_b", [t("o_latent")], [t("attn_out")],
                             attrs={"hidden": h}, layer=layer),
                ])
            layer_ops.extend([
                Operator(f"attn_residual{suffix}", "residual_add", [t("attn_out"), t("x_pre")],
                         [t("x_post")], attrs={"mode": "attn"}, layer=layer),
                Operator(f"hc_collapse{suffix}", "hc_collapse", [t("x_post")], [t("y_hc")],
                         attrs={"hidden": h}, layer=layer),
            ])
            if mlp_type == "hash_moe":
                layer_ops.append(
                    Operator(f"hash_moe_router{suffix}", "hash_moe_router", [t("y_hc")],
                             [t("routing")], attrs={"num_experts": meta.n_routed_experts or 0},
                             layer=layer))
            else:
                layer_ops.append(
                    Operator(f"moe_router{suffix}", "moe_router", [t("y_hc")], [t("routing")],
                             attrs={"num_experts": meta.n_routed_experts or 0,
                                    "num_experts_per_tok": meta.num_experts_per_tok or 1},
                             layer=layer))
            layer_ops.extend([
                Operator(f"moe_experts{suffix}", "moe_experts", [t("y_hc"), t("routing")],
                         [t("expert_out")],
                         attrs={"intermediate": meta.moe_intermediate_size,
                                "num_experts_per_card": (meta.n_routed_experts or 0) // tp_size},
                         layer=layer),
                Operator(f"moe_residual{suffix}", "residual_add", [t("expert_out"), t("y_hc")],
                         [t("y_mlp")], attrs={"mode": "mlp"}, layer=layer),
            ])
            for op in layer_ops:
                op.attrs["num_layers"] = meta.num_hidden_layers
            ops.extend(layer_ops)
            stream = t("y_mlp")
        ops.append(Operator("norm_final", "rmsnorm", [stream], ["y_n"],
                            attrs={"hidden": h, "tp": None}, layer="lm_head"))
        ops.append(Operator("lm_head", "lm_head", ["y_n"], ["logits"],
                            attrs={"vocab": meta.vocab_size, "hidden": h, "tp": "column",
                                   "out_dim_per_card": meta.vocab_size // tp_size},
                            layer="lm_head"))
        return ops
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest -v`
Expected: PASS (all tests, including generic expand tests).

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/graph/builder.py src/llmsim/model/profiles/base.py tests/test_builder.py
git commit -m "feat: dispatch graph building through architecture profiles"
```

---

### Task 7: infershape rules for DeepSeek operators

**Files:**
- Modify: `src/llmsim/graph/infershape.py:1-125`
- Test: `tests/test_infershape.py`

**Interfaces:**
- Consumes: profile `infer_rules()` (empty for generic), `Graph`, `Operator`.
- Produces: `infer_shapes` handles all new op types with zero errors on official DeepSeek configs.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_infershape.py
from llmsim.model.metadata import extract_model_meta
from llmsim.graph.builder import build_graph
from llmsim.graph.infershape import infer_shapes

DEEPSEEK_V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3,
    "num_nextn_predict_layers": 1, "kv_lora_rank": 512, "q_lora_rank": 1536,
    "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}

def test_deepseek_infershape_no_errors():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m, tp_size=2)
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    assert g.tensors["q_latent"].shape == [2, 64, 1536]
    assert g.tensors["ctx"].shape[0:2] == [2, 64]

def test_deepseek_v4_infershape_no_errors():
    v4 = {
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "num_hidden_layers": 4, "hidden_size": 7168, "num_attention_heads": 128,
        "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
        "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
        "num_experts_per_tok": 6, "q_lora_rank": 1536, "index_topk": 512,
        "index_n_heads": 64, "index_head_dim": 128, "o_groups": 16,
        "o_lora_rank": 1024, "hc_mult": 4, "compress_rates": {
            "compressed_sparse_attention": 4, "heavily_compressed_attention": 128},
    }
    m = extract_model_meta(v4)
    g = build_graph(m, tp_size=2)
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    assert g.tensors["csum_compressed_sparse_attention"].shape[0:2] == [2, 16]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_infershape.py -k deepseek -v`
Expected: FAIL with `ValidationIssue error: no infer rule for op_type 'mla_q_a'`.

- [ ] **Step 3: Write minimal implementation**

Extend `_EXPECTED_INPUTS` and add branches in `_apply`:

```python
_EXPECTED_INPUTS.update({
    "mla_q_a": 1, "mla_q_b": 1, "mla_kv_a": 1, "mla_kv_b": 1,
    "attn_mla": 3, "attn": 1, "mla_o_proj": 1, "dense_ffn": 1,
    "hash_moe_router": 1, "mtp_proj": 1, "mtp_block": 1,
    "indexer_q": 1, "indexer_k": 1, "indexer_score": 2, "indexer_topk": 2,
    "compressor_csa": 1, "compressor_hca": 1, "sparse_attn": 3,
    "grouped_o_a": 1, "o_b": 1, "attn_sink": 1,
    "hc_collapse": 1, "hc_expand": 2, "hc_combine": 2, "hyper_head": 1,
})
```

```python
    # inside _apply, before the final else
    elif ot == "mla_q_a":
        out(op.outputs[0], [batch, seq, op.attrs["dim"]])
    elif ot == "mla_q_b":
        n = op.attrs["heads_per_card"]
        out(op.outputs[0], [batch, seq, n * (op.attrs["nope"] + op.attrs["rope"])])
    elif ot == "mla_kv_a":
        out(op.outputs[0], [batch, seq, op.attrs["dim"]])
    elif ot == "mla_kv_b":
        n = graph.meta.num_attention_heads // tp
        out(op.outputs[0], [batch, n, seq, op.attrs["nope"]])
        out(op.outputs[1], [batch, n, seq, op.attrs["v_dim"]])
    elif ot == "attn_mla":
        n = graph.meta.num_attention_heads // tp
        out(op.outputs[0], [batch, seq, n * (graph.meta.v_head_dim or 0)])
    elif ot == "mla_o_proj":
        out(op.outputs[0], [batch, seq, h])
    elif ot in ("dense_ffn", "mtp_block"):
        out(op.outputs[0], [batch, seq, h])
    elif ot == "attn":
        out(op.outputs[0], [batch, seq, nattn // tp * hd])
    elif ot in ("compressor_csa", "compressor_hca"):
        r = op.attrs["ratio"]
        width = 2 * op.attrs["head_dim"] if ot == "compressor_csa" else op.attrs["head_dim"]
        out(op.outputs[0], [batch, seq // r, width])
    elif ot in ("indexer_q", "indexer_k"):
        out(op.outputs[0], [batch, seq, op.attrs["heads"] * op.attrs["head_dim"]])
    elif ot == "indexer_score":
        out(op.outputs[0], [batch, seq, seq])
    elif ot == "indexer_topk":
        out(op.outputs[0], [batch, seq, op.attrs["topk"]], "int32")
    elif ot == "hash_moe_router":
        out(op.outputs[0], [batch, seq, op.attrs["num_experts"]], "float32")
    elif ot == "sparse_attn":
        n = graph.meta.num_attention_heads // tp
        out(op.outputs[0], [batch, seq, n * op.attrs["head_dim"]])
    elif ot == "grouped_o_a":
        out(op.outputs[0], [batch, seq, op.attrs["out_dim"]])
    elif ot == "o_b":
        out(op.outputs[0], [batch, seq, h])
    elif ot == "hc_collapse":
        out(op.outputs[0], [batch, seq, h])
    elif ot == "hc_expand":
        out(op.outputs[0], [batch, seq, op.attrs["hc_mult"], h])
    elif ot == "hc_combine":
        out(op.outputs[0], list(_shape(graph, op.inputs[0])))
    elif ot == "hyper_head":
        out(op.outputs[0], [batch, seq, h])
    elif ot == "mtp_proj":
        out(op.outputs[0], [batch, seq, 2 * h])
```

In `run_validation`, replace the qkv-only check with an architecture-aware check:

```python
    for op in graph.operators:
        if op.op_type == "qkv_proj":
            t = graph.tensors.get(op.outputs[0])
            expect = graph.meta.num_attention_heads + 2 * graph.meta.num_key_value_heads
            dim = t.shape[-1] if (t and t.shape and t.shape[-1] != "") else None
            if dim is not None and dim % expect != 0:
                issues.append(ValidationIssue("error", op.name,
                              f"qkv last dim {dim} not multiple of heads+2*kvheads ({expect})"))
        if op.op_type == "mla_q_b":
            t = graph.tensors.get(op.outputs[0])
            expect = (graph.meta.num_attention_heads // graph.tp_size) * (
                (graph.meta.qk_nope_head_dim or 0) + (graph.meta.qk_rope_head_dim or 0))
            if t and t.shape and t.shape[-1] != expect:
                issues.append(ValidationIssue("error", op.name,
                              f"mla q dim {t.shape[-1]} != {expect}"))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest -v`
Expected: PASS (all tests).

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/graph/infershape.py tests/test_infershape.py
git commit -m "feat: add infershape rules for DeepSeek operators"
```

---

### Task 8: Memory/compute/report/CLI integration, examples and docs

**Files:**
- Modify: `src/llmsim/sim/config.py:108-120`
- Modify: `src/llmsim/sim/memory.py:36-69`
- Modify: `src/llmsim/sim/compute.py:33-48`
- Modify: `src/llmsim/sim/engine.py:42-50`
- Modify: `src/llmsim/cli/main.py:38-69,89-103`
- Create: `examples/models/deepseek-v3/config.json`
- Create: `examples/analyze_deepseek_v3.yaml`
- Modify: `README.md`
- Test: `tests/test_memory.py`, `tests/test_engine.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `meta.weight_stats`, `profile.kv_bytes_per_token`, `profile.attention_flops`.
- Produces: effective quant from checkpoint when not explicit; `[weights]` report section; `report.json/yaml` `model.weights` field; CLI works on DeepSeek mock config.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_memory.py
from llmsim.model.metadata import extract_model_meta
from llmsim.sim.config import framework_from_dict
from llmsim.sim.memory import compute_memory
from llmsim.backends import GPUSpec

V3 = { /* same dict as tests/test_deepseek_v3.py */ }
GPU = GPUSpec(name="h200", tflops_bf16=989.0, mem_bw_gbps=3350.0,
              vram_per_card_gb=141.0)

def test_memory_uses_checkpoint_fp8_by_default():
    meta = extract_model_meta(V3)
    fw = framework_from_dict({})          # no explicit quant
    fw.quant = meta.quant.method if not fw.quant_explicit else fw.quant
    m = compute_memory(meta, fw, GPU)
    assert m.weights_gb == pytest.approx(
        meta.weight_stats.bytes_with_quant("fp8") / fw.tp_size / fw.pp_size / 1e9, rel=1e-6)
    assert m.per_card_detail["dtype_bytes"] == 1.0

def test_memory_kv_cache_deepseek_latent():
    meta = extract_model_meta(V3)
    fw = framework_from_dict({"quant": "fp8"})
    m = compute_memory(meta, fw, GPU)
    expect = (512 + 64) * 61 * 1.0 * fw.batch.max_num_seqs * meta.max_position_embeddings / 1e9
    assert m.kv_cache_gb == pytest.approx(expect)
```

```python
# append to tests/test_cli.py
from llmsim.cli.main import _report_text
from llmsim.model.metadata import extract_model_meta
from llmsim.sim.engine import analysis_to_dict, run_analysis
from llmsim.sim.config import SimConfig
from llmsim.backends import get_gpu, CpuOverheadSpec, InferConfig

def test_report_text_has_weights_section():
    meta = extract_model_meta(V3)
    sc = SimConfig(backend_name="h200")
    sc.framework.quant = meta.quant.method
    res = run_analysis(meta, sc.framework, get_gpu("h200"), sc.cpu, sc.infer)
    text = _report_text(res)
    assert "[weights]" in text and "active_excl_embed" in text
    payload = analysis_to_dict(res)
    assert "weights" in payload["model"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_memory.py tests/test_cli.py -k "checkpoint_fp8 or latent or weights_section" -v`
Expected: FAIL (`FrameworkConfig` has no `quant_explicit`, report lacks `[weights]`).

- [ ] **Step 3: Write minimal implementation**

In `src/llmsim/sim/config.py`, add `quant_explicit: bool = False` to `FrameworkConfig` and set it in `framework_from_dict`:

```python
@dataclass
class FrameworkConfig:
    ...
    quant: str = "bf16"
    quant_explicit: bool = False
    max_model_len: int | None = None
```

```python
def framework_from_dict(d: dict) -> FrameworkConfig:
    d = d or {}
    return FrameworkConfig(
        ...
        quant=str(d.get("quant", "bf16")),
        quant_explicit="quant" in d,
        max_model_len=d.get("max_model_len"),
    )
```

In `src/llmsim/cli/main.py`, apply checkpoint quant before analysis:

```python
    meta = load_meta(resolved)
    if not sc.framework.quant_explicit:
        sc.framework.quant = meta.quant.method
```

In `src/llmsim/sim/memory.py`, replace the weights line:

```python
    weights_gb = meta.weight_stats.bytes_with_quant(dt) / tp / pp / 1e9 \
        if meta.weight_stats else meta.n_params * dt_bytes / tp / pp / 1e9
```

and replace the kv line:

```python
    from ..model.metadata import profile_of
    kv_bytes = profile_of(meta).kv_bytes_per_token(meta, dt, tp, pp=pp)
    kv_gb = kv_bytes * kv_tokens / 1e9
```

`per_card_detail["kv_bytes_per_token"]` must report the same `kv_bytes` value.

In `src/llmsim/sim/compute.py`, replace the attention term:

```python
    from ..model.metadata import profile_of
    attn = profile_of(meta).attention_flops(meta, input_tokens, num_requests, calib, tp)
```

In `_report_text`, insert after the model line:

```python
    if result.meta.weight_stats:
        ws = result.meta.weight_stats
        lines.append("[weights]")
        for c in ws.components:
            lines.append(f"  {c.name:<16} {c.params:>15,}  {c.dtype:<5} "
                         f"{c.bytes / 1e9:>8.2f} GB")
        lines.append(f"  total params  : {ws.total_params:,} (main {ws.main_params:,})")
        lines.append(f"  active params : {ws.active_excl_embed:,} excl embed / "
                     f"{ws.active_incl_embed:,} incl embed")
        lines.append(f"  scale overhead: {ws.scale_overhead_bytes / 1e6:.1f} MB")
```

In `src/llmsim/sim/engine.py`, add an explicit `weights` field to the serialized model section so `report.json` / `report.yaml` expose weight stats directly:

```python
def analysis_to_dict(result: AnalysisResult) -> dict:
    model = dataclass_dict(result.meta)
    if result.meta.weight_stats:
        model["weights"] = dataclass_dict(result.meta.weight_stats)
    return {
        "model": model,
        "gpu": dataclass_dict(result.gpu),
        "framework": dataclass_dict(result.fw),
        "memory": dataclass_dict(result.memory),
        "compute": dataclass_dict(result.compute),
        "warnings": list(result.warnings),
    }
```

Create `examples/models/deepseek-v3/config.json` with the V3 dict from Task 4 plus `"max_position_embeddings": 163840`.

Create `examples/analyze_deepseek_v3.yaml`:

```yaml
model: "examples/models/deepseek-v3"
backend: h200
framework:
  name: vllm
  tp_size: 8
  quant: fp8
  batch: {max_num_seqs: 64, max_num_batched_tokens: 8192, num_requests: 100}
infer: {input_tokens: 2048, output_tokens: 512}
```

Update README: add to 特性 list `FP8 混合精度权重统计、DeepSeek V3/R1/V3.2/V4 非标准架构建模`; add requirement row 10 to 需求映射; add a short section documenting dual口径 and config-only estimation.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest -v`
Expected: PASS (full suite).

Run CLI smoke: `.venv/bin/python -m llmsim.cli.main analyze -c examples/analyze_deepseek_v3.yaml -o out/deepseek`
Expected: exit 0, `out/deepseek/report.txt` contains `[weights]` and `active excl embed` numbers near 36.6B; `graph.json` contains `mla_q_a`.

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/sim src/llmsim/cli/main.py examples README.md tests/test_memory.py tests/test_cli.py
git commit -m "feat: integrate FP8 weight stats into memory, compute and report"
```

---

## Execution handoff

Plan complete. After saving, offer the execution choice (subagent-driven vs inline) per the writing-plans skill.
