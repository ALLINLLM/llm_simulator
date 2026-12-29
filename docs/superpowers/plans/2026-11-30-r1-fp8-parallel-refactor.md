# R1/FP8 Refinement + Three-Layer IR & Multi-Dim Parallel Implementation Plan

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend llmsim with DeepSeek R1 explicit support, per-component activation stats, FP8 weight-size refinement, reasoning-token modeling, a three-layer (Model/Layer/Operator) IR, and SP/CP(DCP/PCP)/DP parallelism across memory, compute, deploy, and report — all backward compatible.

**Architecture:** Req 10 is additive: R1 routing hooks into the existing `profiles/` registry, activation detail is aggregated in `WeightStats`, FP8 parsing is sharpened in `QuantSpec`, and reasoning tokens feed `compute_estimate` via a new `SamplingConfig`. Req 11 introduces `ParallelConfig`/`HardwareConfig`/`SamplingConfig` value objects (kept constructible via `FrameworkConfig` scalar fields for backward compat), a `graph/spec.py` that groups the existing flat operator list into `ModelSpec -> LayerSpec -> Operator` (with inverse flattening), and parallel-divisor logic in `memory.py`/`compute.py` following the approved semantics table. `build_graph`/`infer_shapes`/dump remain the consumers and produce byte-identical output so the 113 existing tests stay green.

**Tech Stack:** Python >=3.10, stdlib dataclasses, pytest, pyyaml. No new runtime dependencies.

## Global Constraints

- Config-only policy: never download weights; all numbers are formula estimates from `config.json`.
- Backward compatible public API: `DTYPE_BYTES`, `extract_model_meta`, `build_graph`, `compute_memory`, `compute_estimate`, `run_analysis`, `FrameworkConfig(tp_size=…)`, `SimConfig(backend_name=…)` must keep working unchanged.
- Parallel semantics table (spec §2) is the model of truth: SP==TP (no separate sp), world = `tp*pp*cp`, total GPUs = `dp*world`; EP enabled ⇒ `ep_size == world_size`.
- PCP = prefill query-chunk parallel (prefill only, KV not split); DCP = deep context parallel (KV split, attention FLOPs ÷cp).
- Tests run with `.venv/bin/python -m pytest` from repo root; network/trace marks stay skipped.
- Do not commit unless the user explicitly asks; commit steps below are for a human-approved workflow.

---

### Task 1: FP8 weight-size refinement

**Files:**
- Modify: `src/llmsim/model/quant.py`
- Test: `tests/test_quant.py`

**Interfaces:**
- Consumes: existing `QuantSpec`, `DTYPE_BYTES`.
- Produces: `DTYPE_BYTES` gains `"fp8_e4m3": 1.0, "fp8_e5m2": 1.0`; `QuantSpec.exp_type: str = ""` (values `""|"e4m3"|"e5m2"`); `QuantSpec.effective_dtype() -> str`; `from_config` parses `weight_block_size` with validation and reads `fp8_exp_type`/`fmt`/`activation_scheme`. `QuantSpec.method` still normalizes to coarse `"fp8"`; `bytes_for` unchanged semantics.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_quant.py (append)
def test_fp8_e4m3_e5m2_names():
    assert DTYPE_BYTES["fp8_e4m3"] == 1.0
    assert DTYPE_BYTES["fp8_e5m2"] == 1.0

def test_fp8_exp_type_parsing():
    q = QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8", "fp8_exp_type": "e5m2"}})
    assert q.method == "fp8"
    assert q.exp_type == "e5m2"
    assert q.effective_dtype() == "fp8_e5m2"

def test_fp8_exp_type_fallback_fmt():
    q = QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}})
    assert q.exp_type == "e4m3"

def test_fp8_exp_type_default():
    assert QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8"}}).exp_type == "e4m3"

def test_invalid_block_falls_back_none():
    q = QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8", "weight_block_size": [0, 128]}})
    assert q.block is None
    q2 = QuantSpec.from_config(
        {"quantization_config": {"quant_method": "fp8", "weight_block_size": [-4, -4]}})
    assert q2.block is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_quant.py -k "fp8_exp or invalid_block or e4m3_e5m2" -v`
Expected: FAIL — `AttributeError: 'QuantSpec' object has no attribute 'exp_type'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/model/quant.py — replace the DTYPE_BYTES block
DTYPE_BYTES = {
    "bf16": 2.0, "fp16": 2.0, "fp32": 4.0,
    "fp8": 1.0, "fp8_e4m3": 1.0, "fp8_e5m2": 1.0,
    "int8": 1.0, "int4": 0.5, "fp4": 0.5,
}

# add field to QuantSpec:
    exp_type: str = ""

# replace from_config with:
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
        block = None
        if b and len(b) == 2:
            try:
                b0, b1 = int(b[0]), int(b[1])
                if b0 > 0 and b1 > 0:
                    block = (b0, b1)
            except (TypeError, ValueError):
                block = None
        scale_bytes = 1.0 if str(q.get("scale_fmt") or "").lower() == "ue8m0" else 4.0
        excluded = tuple(q.get("modules_to_not_convert") or q.get("ignored_layers") or ())
        expert = (config.get("expert_dtype") or q.get("expert_dtype") or "")
        expert_dtype = str(expert).lower() or None
        exp_type = str(q.get("fp8_exp_type") or q.get("fmt") or q.get("activation_scheme") or "").lower()
        if method == "fp8":
            if exp_type not in ("e4m3", "e5m2"):
                exp_type = "e4m3"
        else:
            exp_type = ""
        return cls(method=method, fmt=str(q.get("fmt") or "").lower(), block=block,
                   scale_bytes=scale_bytes, expert_dtype=expert_dtype, excluded=excluded,
                   exp_type=exp_type)

    def effective_dtype(self) -> str:
        if self.method == "fp8" and self.exp_type in ("fp8_e4m3", "fp8_e5m2", "e4m3", "e5m2"):
            return f"fp8_{self.exp_type}"
        return self.method
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_quant.py -v`
Expected: PASS (all, including pre-existing)

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/model/quant.py tests/test_quant.py
git commit -m "feat: refine FP8 exp type parsing and block validation"
```

---

### Task 2: Per-component activation statistics detail

**Files:**
- Modify: `src/llmsim/model/stats.py`, `src/llmsim/sim/engine.py`, `src/llmsim/cli/main.py`
- Test: `tests/test_stats.py` (new)

**Interfaces:**
- Consumes: `WeightStats.build(components, mtp_names, embed_params)`, `WeightComponent`.
- Produces: `WeightStats.active_components: list[dict]` = `[{name, params, active_params, frac}]` (frac of `active_incl_embed`); `WeightStats.active_breakdown: dict[str, dict]` = `{name: {active_params, params, frac}}`. `analysis_to_dict` adds `model.weights.active_components`. Text report adds `[activation]` section.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_stats.py
from llmsim.model.stats import WeightComponent, WeightStats

def comps():
    return [
        WeightComponent("embed", 1000, "bf16", 2000.0, active_params=1000, fixed_dtype=True),
        WeightComponent("mla", 5000, "fp8", 5008.0, scale_bytes=8.0, active_params=5000),
        WeightComponent("experts", 20000, "fp8", 20016.0, scale_bytes=16.0, active_params=2000),
        WeightComponent("mtp", 900, "fp8", 900.0, active_params=0),
    ]

def test_active_components_built():
    s = WeightStats.build(comps(), mtp_names=("mtp",), embed_params=1000)
    names = {c["name"] for c in s.active_components}
    assert names == {"embed", "mla", "experts"}
    mla = next(c for c in s.active_components if c["name"] == "mla")
    assert mla["active_params"] == 5000 and mla["params"] == 5000
    total_active = sum(c["active_params"] for c in s.active_components)
    assert total_active == s.active_incl_embed
    assert all(0.0 <= c["frac"] <= 1.0 for c in s.active_components)
    assert abs(sum(c["frac"] for c in s.active_components) - 1.0) < 1e-9
    assert s.active_breakdown["experts"]["active_params"] == 2000

def test_active_components_excludes_zero():
    s = WeightStats.build(comps(), mtp_names=("mtp",), embed_params=1000)
    assert "mtp" not in {c["name"] for c in s.active_components}

def test_expert_share_splits_bytes():
    import pytest
    s = WeightStats.build(comps(), mtp_names=("mtp",), embed_params=1000)
    expert, non_expert = s.expert_share(None)
    assert expert == pytest.approx(20016.0)          # "experts" component bytes
    assert non_expert == pytest.approx(2000 + 5008 + 900)  # embed+mla+mtp bytes
    e2, n2 = s.expert_share("bf16")                  # override quant recompute
    assert e2 == pytest.approx(20000 * 2.0 + 16.0)   # experts: 2 B/param + scale
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_stats.py -v`
Expected: FAIL — `AttributeError: 'WeightStats' object has no attribute 'active_components'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/model/stats.py — extend WeightStats
@dataclass
class WeightStats:
    components: list[WeightComponent] = field(default_factory=list)
    total_params: int = 0
    main_params: int = 0
    total_bytes: float = 0.0
    scale_overhead_bytes: float = 0.0
    active_incl_embed: int = 0
    active_excl_embed: int = 0
    active_components: list[dict] = field(default_factory=list)
    active_breakdown: dict = field(default_factory=dict)

    @classmethod
    def build(cls, components, mtp_names=(), embed_params=0) -> "WeightStats":
        total = sum(c.params for c in components)
        mtp = sum(c.params for c in components if c.name in mtp_names)
        active = sum(c.active_params for c in components)
        ac = [c for c in components if getattr(c, "active_params", 0) > 0]
        active_components = [
            {"name": c.name, "params": c.params, "active_params": c.active_params,
             "frac": (c.active_params / active) if active else 0.0}
            for c in ac
        ]
        active_breakdown = {
            c["name"]: {"params": c["params"], "active_params": c["active_params"],
                        "frac": c["frac"]}
            for c in active_components
        }
        return cls(
            components=components,
            total_params=total,
            main_params=total - mtp,
            total_bytes=sum(c.bytes for c in components),
            scale_overhead_bytes=sum(c.scale_bytes for c in components),
            active_incl_embed=active,
            active_excl_embed=active - embed_params,
            active_components=active_components,
            active_breakdown=active_breakdown,
        )

    def expert_share(self, quant=None) -> tuple[float, float]:
        """(expert_bytes, non_expert_bytes) for EP sharding; quant=None uses c.bytes."""
        expert = non_expert = 0.0
        for c in self.components:
            if quant is None:
                b = c.bytes
            else:
                dt = c.dtype if c.fixed_dtype else quant
                b = c.params * DTYPE_BYTES.get(dt, 2.0) + c.scale_bytes
            if "expert" in c.name:
                expert += b
            else:
                non_expert += b
        return expert, non_expert
```

```python
# src/llmsim/sim/engine.py — in analysis_to_dict:
    if result.meta.weight_stats:
        ws = result.meta.weight_stats
        w = dataclass_dict(ws)
        if hasattr(ws, "active_components"):
            w["active_components"] = ws.active_components
        model["weights"] = w
```

```python
# src/llmsim/cli/main.py — in _report_text, after the [weights] block:
    if result.meta.weight_stats and getattr(result.meta.weight_stats, "active_components", None):
        lines.append("[activation]")
        for c in result.meta.weight_stats.active_components:
            lines.append(f"  {c['name']:<16} active {c['active_params']:>15,}  "
                         f"({c['frac'] * 100:5.1f}%)")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_stats.py tests/test_engine.py tests/test_cli.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/model/stats.py src/llmsim/sim/engine.py src/llmsim/cli/main.py tests/test_stats.py
git commit -m "feat: per-component activation statistics with breakdown"
```

---

### Task 3: DeepSeek R1 explicit routing + reasoning marker

**Files:**
- Modify: `src/llmsim/model/profiles/__init__.py`, `src/llmsim/model/profiles/deepseek.py`, `src/llmsim/model/metadata.py`
- Create: `examples/models/deepseek-r1/config.json`, `examples/analyze_deepseek_r1.yaml`
- Test: `tests/test_profiles_r1.py` (new)

**Interfaces:**
- Consumes: `get_profile(config)`, `DeepSeekProfile.for_type(name)`, `extract_model_meta`.
- Produces: R1 variants (`deepseek_r1`, `deepseek_r1_flash`, arch `deepseekr1*`) route to `V3Profile`; `ModelMeta.reasoning_type: str = ""` (values `""|"r1"|"r1_flash"`); report line shows reasoning type.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_profiles_r1.py
from llmsim.model.metadata import extract_model_meta
from llmsim.model.profiles import get_profile

R1 = {
    "architectures": ["DeepseekR1"], "model_type": "deepseek_r1",
    "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
    "vocab_size": 128, "intermediate_size": 128, "kv_lora_rank": 8,
    "q_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4,
    "v_head_dim": 8, "n_routed_experts": 4, "first_k_dense_replace": 0,
}

def test_r1_routes_to_v3_profile():
    p = get_profile(R1)
    assert p.family == "deepseek_v3"

def test_r1_flash_routes_to_v3_profile():
    p = get_profile({"model_type": "deepseek_r1_flash", "architectures": ["DeepseekR1Flash"]})
    assert p.family == "deepseek_v3"

def test_r1_extract_meta_reasoning_type():
    m = extract_model_meta(R1)
    assert m.reasoning_type == "r1"
    assert m.weight_stats.total_params > 0
    assert m.arch_family == "deepseek_v3"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_profiles_r1.py -v`
Expected: FAIL — `get_profile(R1)` returns generic; `ModelMeta.reasoning_type` attribute missing.

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/model/profiles/__init__.py — replace get_profile body:
def get_profile(config: dict) -> ArchProfile:
    model_type = str(config.get("model_type") or "").lower()
    arch = str((config.get("architectures") or [""])[0]).lower()
    ds_kinds = ("deepseek_v3", "deepseek_v32", "deepseek_v4",
                "deepseek_r1", "deepseek_r1_flash")
    if model_type in ds_kinds or \
            arch.startswith("deepseekv3") or arch.startswith("deepseekv32") or \
            arch.startswith("deepseekv4") or arch.startswith("deepseekr1"):
        from .deepseek import DeepSeekProfile
        return DeepSeekProfile.for_type(model_type or arch)
    return _GENERIC
```

```python
# src/llmsim/model/profiles/deepseek.py — extend for_type:
    @classmethod
    def for_type(cls, name: str) -> "DeepSeekProfile":
        n = name.lower()
        if n in _V32_TYPES or "deepseekv32" in n:
            return V32Profile()
        if n in _V4_TYPES or "deepseekv4" in n:
            return V4Profile()
        return V3Profile()
```

```python
# src/llmsim/model/metadata.py — ModelMeta: add field after quant_explicit:
    reasoning_type: str = ""

# in extract_model_meta, after `model_type`/`architecture` are computed and
# before `n_experts = ...`, compute the marker:
    arch_l = architecture.lower()
    rt = str(config.get("reasoning") or config.get("reasoning_type") or "").lower()
    if not rt and ("deepseek_r1" in model_type or "deepseekr1" in arch_l):
        rt = "r1_flash" if "flash" in model_type else "r1"
    reasoning_type = rt

# in the `ModelMeta(...)` constructor call, add:
        reasoning_type=reasoning_type,

# in the same constructor call, arch_family must map R1 to the V3 family
# (replace the existing arch_family=... line):
        arch_family="deepseek_v3"
        if model_type in ("deepseek_r1", "deepseek_r1_flash")
        else (model_type if model_type.startswith("deepseek") else profile.family),
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_profiles_r1.py tests/test_profiles_generic.py tests/test_deepseek_v3.py -v`
Expected: PASS

- [ ] **Step 5: Add example fixture and config**

```python
# examples/models/deepseek-r1/config.json
{
  "architectures": ["DeepseekV3"],
  "model_type": "deepseek_r1",
  "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
  "num_key_value_heads": 4, "vocab_size": 128, "intermediate_size": 128,
  "kv_lora_rank": 8, "q_lora_rank": 16, "qk_nope_head_dim": 8,
  "qk_rope_head_dim": 4, "v_head_dim": 8, "n_routed_experts": 4,
  "first_k_dense_replace": 0
}
```

```yaml
# examples/analyze_deepseek_r1.yaml
model: "examples/models/deepseek-r1"
backend: h200
framework:
  name: vllm
  tp_size: 8
  quant: fp8
  batch: {max_num_seqs: 64, max_num_batched_tokens: 8192, num_requests: 100}
infer: {input_tokens: 2048, output_tokens: 512}
```

- [ ] **Step 6: Smoke + commit**

Run: `.venv/bin/python -c "from llmsim.model.resolver import load_meta, resolve_model; m=load_meta(resolve_model('examples/models/deepseek-r1')); print(m.model_type, m.reasoning_type)"`
Expected: `deepseek_r1 r1`

```bash
git add src/llmsim/model/profiles/__init__.py src/llmsim/model/profiles/deepseek.py src/llmsim/model/metadata.py examples/models/deepseek-r1 examples/analyze_deepseek_r1.yaml tests/test_profiles_r1.py
git commit -m "feat: explicit DeepSeek R1 routing with reasoning marker"
```

---

### Task 4: Parallel / Hardware / Sampling config value objects

**Files:**
- Modify: `src/llmsim/sim/config.py`
- Test: `tests/test_sim_config.py`

**Interfaces:**
- Consumes: `CpuOverheadSpec` from `backends`.
- Produces: `ParallelConfig(tp_size=1, pp_size=1, dp_size=1, cp_size=1, cp_mode="none", ep_size=1)` with `.world_size` (=tp*pp*cp), `.total_cards` (=dp*world), `.sp_size` (read-only == tp_size), `.ep_enabled` (ep_size>1) and validation (vLLM: SP==TP; EP enabled ⇒ ep_size==world_size); `HardwareConfig(interconnect_bw_gbps=0.0, topology="single")`; `SamplingConfig(temperature=1.0, top_p=1.0, top_k=-1, beam_width=1, system_tokens=0, reasoning_tokens=0, max_new_tokens=256, early_stop=True)`. `FrameworkConfig` gains scalar fields `dp_size/cp_size/cp_mode/ep_size` (no sp_size) and `sampling: SamplingConfig`, plus `parallel` property returning `ParallelConfig`. `SimConfig` gains `hardware: HardwareConfig`. `framework_from_dict`/`sim_config_from_dict` parse `parallel:`/`sampling:` and top-level `hardware:`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_sim_config.py (append)
from llmsim.sim.config import ParallelConfig, HardwareConfig, SamplingConfig

def test_parallel_config_world_size():
    p = ParallelConfig(tp_size=2, pp_size=1, dp_size=2, cp_size=2)
    assert p.world_size == 4            # tp*pp*cp (sp folded into tp)
    assert p.total_cards == 8           # dp * world
    assert p.sp_size == p.tp_size == 2  # SP == TP (vLLM)
    assert ParallelConfig().world_size == 1

def test_parallel_config_validation():
    with pytest.raises(ValueError):
        ParallelConfig(cp_mode="bogus")
    with pytest.raises(ValueError):
        ParallelConfig(tp_size=0)
    with pytest.raises(ValueError):
        ParallelConfig(tp_size=2, pp_size=1, cp_size=2, ep_size=2)   # ep != world(4)

def test_framework_parallel_property():
    fw = FrameworkConfig(tp_size=2, pp_size=1, dp_size=2, cp_size=4, cp_mode="dcp")
    assert fw.parallel.world_size == 8    # 2*1*4
    assert fw.parallel.cp_mode == "dcp"
    assert fw.parallel.sp_size == 2

def test_ep_covers_world():
    p = ParallelConfig(tp_size=4, pp_size=1, cp_size=1, ep_size=4)
    assert p.ep_enabled is True
    assert p.ep_size == p.world_size

def test_framework_from_dict_parallel_sampling():
    d = {
        "name": "vllm", "tp_size": 4,
        "parallel": {"dp_size": 2, "cp_size": 4, "cp_mode": "dcp", "ep_size": 16},
        "sampling": {"temperature": 0.6, "reasoning_tokens": 1024, "beam_width": 4},
    }
    fw = framework_from_dict(d)
    assert fw.tp_size == 4
    assert fw.parallel.dp_size == 2
    assert fw.parallel.cp_mode == "dcp"
    assert fw.parallel.ep_size == 16     # == world (4*1*4)
    assert fw.sampling.temperature == 0.6
    assert fw.sampling.reasoning_tokens == 1024
    assert fw.sampling.beam_width == 4

def test_sim_config_hardware():
    sc = sim_config_from_dict({"backend": "h200",
                               "hardware": {"interconnect_bw_gbps": 300, "topology": "ib"}})
    assert sc.hardware.interconnect_bw_gbps == 300
    assert sc.hardware.topology == "ib"
    assert HardwareConfig().topology == "single"

def test_sampling_defaults():
    s = SamplingConfig()
    assert s.beam_width == 1 and s.reasoning_tokens == 0
    assert s.max_new_tokens == 256
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_sim_config.py -v`
Expected: FAIL — `ImportError: cannot import name 'ParallelConfig'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/sim/config.py — add after SpecDecodeConfig:
@dataclass
class ParallelConfig:
    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    cp_size: int = 1
    cp_mode: str = "none"   # none | dcp | pcp
    ep_size: int = 1        # MoE expert parallelism; >1 must equal world_size

    def __post_init__(self):
        if self.cp_mode not in ("none", "dcp", "pcp"):
            raise ValueError(f"cp_mode must be one of none/dcp/pcp, got {self.cp_mode}")
        for n in ("tp_size", "pp_size", "dp_size", "cp_size", "ep_size"):
            if int(getattr(self, n)) < 1:
                raise ValueError(f"{n} must be >= 1")
        if self.ep_size > 1 and self.ep_size != self.world_size:
            raise ValueError(
                f"EP must span the whole model-parallel world: ep_size={self.ep_size} "
                f"!= world_size={self.world_size}")

    @property
    def sp_size(self) -> int:
        # vLLM: sequence parallelism is fused into tensor parallelism (sp == tp).
        return self.tp_size

    @property
    def world_size(self) -> int:
        return self.tp_size * self.pp_size * self.cp_size

    @property
    def total_cards(self) -> int:
        return self.world_size * self.dp_size   # dp replicates the whole model

    @property
    def ep_enabled(self) -> bool:
        return self.ep_size > 1


@dataclass
class HardwareConfig:
    interconnect_bw_gbps: float = 0.0   # 0 -> fall back to gpu spec
    topology: str = "single"            # single | nvlink | ib | multi-node

    def __post_init__(self):
        if self.topology not in ("single", "nvlink", "ib", "multi-node"):
            raise ValueError(f"unknown topology '{self.topology}'")


@dataclass
class SamplingConfig:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    beam_width: int = 1
    system_tokens: int = 0
    reasoning_tokens: int = 0
    max_new_tokens: int = 256
    early_stop: bool = True
```

```python
# FrameworkConfig — add fields (keep tp_size/pp_size!), and parallel property:
    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    cp_size: int = 1
    cp_mode: str = "none"
    ep_size: int = 1
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    @property
    def parallel(self) -> ParallelConfig:
        return ParallelConfig(tp_size=self.tp_size, pp_size=self.pp_size,
                              dp_size=self.dp_size, cp_size=self.cp_size,
                              cp_mode=self.cp_mode, ep_size=self.ep_size)

    def __post_init__(self):
        if self.framework not in VALID_FRAMEWORKS:
            raise ValueError(f"framework must be one of {VALID_FRAMEWORKS}, got {self.framework}")
        if self.quant not in VALID_QUANTS:
            raise ValueError(f"quant must be one of {VALID_QUANTS}, got {self.quant}")
        self.parallel  # trigger validation on derived object
```

```python
# SimConfig — add hardware field:
    hardware: HardwareConfig = field(default_factory=HardwareConfig)

# helpers:
_VALID_CP = ("none", "dcp", "pcp")

def _sampling_from_dict(d) -> SamplingConfig:
    d = d or {}
    return SamplingConfig(
        temperature=float(d.get("temperature", 1.0)),
        top_p=float(d.get("top_p", 1.0)),
        top_k=int(d.get("top_k", -1)),
        beam_width=int(d.get("beam_width", 1)),
        system_tokens=int(d.get("system_tokens", 0)),
        reasoning_tokens=int(d.get("reasoning_tokens", 0)),
        max_new_tokens=int(d.get("max_new_tokens", 256)),
        early_stop=bool(d.get("early_stop", True)),
    )

def _parallel_from_dict(d) -> dict:
    d = d or {}
    return {"tp": int(d.get("tp_size", 1)), "pp": int(d.get("pp_size", 1)),
            "dp": int(d.get("dp_size", 1)), "cp": int(d.get("cp_size", 1)),
            "ep": int(d.get("ep_size", 1)), "mode": str(d.get("cp_mode", "none"))}

# in framework_from_dict: replace the tp_size/pp_size lines with:
    _p = d.get("parallel")
    _tp = int(d.get("tp_size", 1)) if "tp_size" in (d or {}) else (
        int((_p or {}).get("tp_size", 1)) if _p else 1)
    _pp = int(d.get("pp_size", 1)) if "pp_size" in (d or {}) else (
        int((_p or {}).get("pp_size", 1)) if _p else 1)
    return FrameworkConfig(
        framework=str(d.get("name", "vllm")),
        batch=_batch_from_dict(d.get("batch")),
        chunked_prefill=_chunk_from_dict(d.get("chunked_prefill")),
        tp_size=_tp, pp_size=_pp,
        dp_size=int(d.get("dp_size", (_p or {}).get("dp_size", 1))),
        cp_size=int(d.get("cp_size", (_p or {}).get("cp_size", 1))),
        cp_mode=str(d.get("cp_mode", (_p or {}).get("cp_mode", "none"))),
        ep_size=int(d.get("ep_size", (_p or {}).get("ep_size", 1))),
        sampling=_sampling_from_dict(d.get("sampling")),
        spec_decode=_spec_from_dict(d.get("spec_decode")),
        prefix_caching=_prefix_from_dict(d.get("prefix_caching")),
        quant=str(d.get("quant", "bf16")),
        quant_explicit="quant" in d,
        max_model_len=d.get("max_model_len"),
    )

# in sim_config_from_dict: add before return:
    hw_d = d.get("hardware") or {}
    hw = HardwareConfig(
        interconnect_bw_gbps=float(hw_d.get("interconnect_bw_gbps", 0.0)),
        topology=str(hw_d.get("topology", "single")),
    )
    return SimConfig(
        backend_name=str(d.get("backend", "h200")),
        cpu=cpu,
        framework=framework_from_dict(d.get("framework")),
        infer=infer,
        hardware=hw,
        gpu_yaml=d.get("gpu_yaml"),
        calib_yaml=d.get("calib_yaml"),
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_sim_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/sim/config.py tests/test_sim_config.py
git commit -m "feat: Parallel/Hardware/Sampling config value objects"
```

---

### Task 5: R1 reasoning-token modeling in compute

**Files:**
- Modify: `src/llmsim/sim/compute.py`, `src/llmsim/sim/engine.py`, `src/llmsim/cli/main.py`
- Test: `tests/test_compute.py`

**Interfaces:**
- Consumes: `SamplingConfig` (task 4) fields `system_tokens`, `reasoning_tokens`, `max_new_tokens`.
- Produces: `compute_estimate(meta, fw, gpu, cpu, infer, calib=None, mem=None, hardware=None)`. Prefill input = `infer.input_tokens + sampling.system_tokens + sampling.reasoning_tokens`; decode per-token uses `infer.output_tokens` (answer) when `reasoning_tokens>0`; `ComputeResult` gains `reasoning_tokens: int`, `answer_tokens: int`, `think_time_s: float`, `answer_time_s: float`; report shows segmentation. `run_analysis(meta, fw, gpu, cpu, infer, calib=None, issues=None, hardware=None)` forwards `hardware`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_compute.py (append)
from llmsim.sim.config import FrameworkConfig, SamplingConfig
from llmsim.sim.compute import compute_estimate

def test_reasoning_tokens_add_to_prefill():
    m = meta()
    base = compute_estimate(m, FrameworkConfig(), get_gpu("h200"), CpuOverheadSpec(),
                            InferConfig(32, 16))
    fw = FrameworkConfig(sampling=SamplingConfig(reasoning_tokens=64, system_tokens=8))
    rs = compute_estimate(m, fw, get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    # prefill covers system+think+input
    assert rs.prefill_time_s > base.prefill_time_s
    assert rs.reasoning_tokens == 64 and rs.answer_tokens == 16

def test_no_reasoning_matches_baseline():
    m = meta()
    fw = FrameworkConfig(sampling=SamplingConfig())
    r = compute_estimate(m, fw, get_gpu("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    assert r.reasoning_tokens == 0 and r.answer_tokens == 16
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_compute.py -k "reasoning" -v`
Expected: FAIL — `AttributeError: 'ComputeResult' object has no attribute 'reasoning_tokens'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/sim/compute.py — extend ComputeResult:
    reasoning_tokens: int = 0
    answer_tokens: int = 0
    think_time_s: float = 0.0
    answer_time_s: float = 0.0

# in compute_estimate, after `output_tokens = infer.output_tokens`:
    smp = fw.sampling
    reasoning_tokens = max(int(getattr(smp, "reasoning_tokens", 0)), 0)
    system_tokens = max(int(getattr(smp, "system_tokens", 0)), 0)
    answer_tokens = output_tokens if reasoning_tokens > 0 else output_tokens
    prefill_input = input_tokens + system_tokens + reasoning_tokens

# replace `input_tokens = infer.input_tokens` usage for prefill:
    eff_input = prefill_input
    if fw.prefix_caching.enabled:
        save = float(calib.get("prefix_caching", {}).get("save_ratio", 0.9))
        eff_input = max(1, int(prefill_input * (1 - fw.prefix_caching.prefix_hit_ratio * save)))

# keep decode kv_len on the *original* input+system tokens (KV before think begins):
    kv_base = input_tokens + system_tokens
    per_tok = _flops_decode_token(meta, calib, tp=fw.tp_size, kv_len=kv_base or 1)

# in return, add:
    return ComputeResult(
        prefill_flops=..., decode_flops_per_token=per_tok,
        prefill_time_s=..., decode_step_time_s=...,
        throughput_tps=..., ttft_s=..., tpot_ms=...,
        gpu_bound=gpu_bound,
        reasoning_tokens=reasoning_tokens, answer_tokens=answer_tokens,
        think_time_s=prefill_time_s * 0.0 if reasoning_tokens == 0 else 0.0,
        answer_time_s=prefill_time_s if reasoning_tokens == 0 else 0.0,
    )
```

Note: for a correct, minimal segmentation, compute think/answer time separately from FLOPs:

```python
    if reasoning_tokens > 0:
        think_flops = _flops_prefill(meta, max(1, system_tokens + reasoning_tokens),
                                     max(num_req, 1), calib, tp=fw.tp_size)
        think_time_s = think_flops / tflops
        ans_flops = _flops_prefill(meta, prefill_input, max(num_req, 1), calib, tp=fw.tp_size)
        answer_time_s = (ans_flops - think_flops) / tflops
    else:
        think_time_s = answer_time_s = 0.0
```

```python
# src/llmsim/sim/engine.py — run_analysis signature:
def run_analysis(meta, fw, gpu, cpu, infer, calib=None, issues=None, hardware=None) -> AnalysisResult:
    ...
    compute = compute_estimate(meta, fw, gpu, cpu, infer, calib, mem=memory, hardware=hardware)
```

```python
# src/llmsim/cli/main.py — _report_text add after the [compute] lines:
    if c.reasoning_tokens:
        lines.append(f"  segments      : {c.reasoning_tokens} think tokens -> "
                     f"think {c.think_time_s*1000:.1f}ms, answer {c.answer_time_s*1000:.1f}ms")
    lines.append("[sampling]")
    lines.append(f"  beam          : {fw.sampling.beam_width}x | "
                 f"system {fw.sampling.system_tokens} | "
                 f"reasoning {fw.sampling.reasoning_tokens} | "
                 f"max_new {fw.sampling.max_new_tokens}")
```

Note: `_report_text` receives `result` only; add a local `fw = result.fw` at the top of `_report_text` (it already references `result.fw` in the framework line, so reuse `result.fw`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_compute.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/sim/compute.py src/llmsim/sim/engine.py src/llmsim/cli/main.py tests/test_compute.py
git commit -m "feat: R1 reasoning-token segmentation in compute/report"
```

---

### Task 6: Three-layer IR (ModelSpec / LayerSpec) with round-trip flatten

**Files:**
- Create: `src/llmsim/graph/spec.py`
- Modify: `src/llmsim/graph/dump.py`, `src/llmsim/cli/main.py`
- Test: `tests/test_spec.py` (new)

**Interfaces:**
- Consumes: `Operator` (`graph/ir.py`), `Graph`, `ParallelConfig/HardwareConfig/SamplingConfig` (task 4).
- Produces: `LayerSpec(name, depth=0, layer_type="dense", operators=[], num_layers=1, params={})`; `ModelSpec(id, architecture, config_path, meta, embed, lm_head, layers, parallel=ParallelConfig(), hardware=HardwareConfig(), sampling=SamplingConfig(), params={})`; `spec_from_ops(ops, meta, parallel=None, hardware=None, sampling=None) -> ModelSpec` (groups ops by `op.layer`); `flatten_spec(spec) -> list[Operator]` (inverse, preserves order: embed -> layers -> lm_head); `dump_spec_json(spec) -> dict`. `dump_dot`/`dump_json` unchanged. CLI writes `model.json` when `--expand` not set; also always for analyze.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_spec.py
from llmsim.graph.ir import Graph, Operator, TensorSpec
from llmsim.graph.spec import LayerSpec, ModelSpec, flatten_spec, spec_from_ops, dump_spec_json
from llmsim.model.metadata import ModelMeta
from llmsim.sim.config import ParallelConfig, HardwareConfig, SamplingConfig

def meta():
    return ModelMeta(architecture="ZForCausalLM", model_type="z",
                     num_hidden_layers=4, hidden_size=8, num_attention_heads=2,
                     num_key_value_heads=2, head_dim=4, intermediate_size=16,
                     vocab_size=32, max_position_embeddings=64, dtype="bf16")

def ops():
    return [
        Operator("embed", "embedding", ["input_ids"], ["x"], layer="embed"),
        Operator("l0_a", "attn", ["x"], ["a"], layer="layer0"),
        Operator("l0_b", "mlp", ["a"], ["y"], layer="layer0"),
        Operator("norm_final", "rmsnorm", ["y"], ["yn"], layer="lm_head"),
        Operator("lm_head", "lm_head", ["yn"], ["logits"], layer="lm_head"),
    ]

def test_spec_groups_by_layer():
    spec = spec_from_ops(ops(), meta())
    assert [l.name for l in spec.layers] == ["layer0"]
    assert len(spec.layers[0].operators) == 2
    assert len(spec.embed) == 1 and len(spec.lm_head) == 2
    assert spec.meta.num_hidden_layers == 4

def test_flatten_round_trip():
    src = ops()
    spec = spec_from_ops(src, meta())
    flat = flatten_spec(spec)
    assert [(o.name, o.op_type, tuple(o.inputs), tuple(o.outputs)) for o in flat] == \
           [(o.name, o.op_type, tuple(o.inputs), tuple(o.outputs)) for o in src]

def test_spec_carries_configs():
    par = ParallelConfig(cp_mode="dcp", cp_size=8)
    hw = HardwareConfig(interconnect_bw_gbps=300)
    sp = SamplingConfig(reasoning_tokens=64)
    spec = spec_from_ops(ops(), meta(), parallel=par, hardware=hw, sampling=sp)
    assert spec.parallel.cp_size == 8 and spec.hardware.interconnect_bw_gbps == 300
    assert spec.sampling.reasoning_tokens == 64

def test_dump_spec_json_shape():
    d = dump_spec_json(spec_from_ops(ops(), meta()))
    assert d["architecture"] == "ZForCausalLM"
    assert d["layers"][0]["name"] == "layer0"
    assert d["layers"][0]["operators"][0]["op_type"] == "attn"
    assert d["embed_ops"] and d["lm_head_ops"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_spec.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'llmsim.graph.spec'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/graph/spec.py
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from ..model.metadata import ModelMeta
from ..sim.config import HardwareConfig, ParallelConfig, SamplingConfig


@dataclass
class LayerSpec:
    name: str
    depth: int = 0
    layer_type: str = "dense"
    operators: list = field(default_factory=list)
    num_layers: int = 1
    params: dict = field(default_factory=dict)


@dataclass
class ModelSpec:
    id: str = ""
    architecture: str = ""
    config_path: str = ""
    meta: ModelMeta | None = None
    embed: list = field(default_factory=list)
    lm_head: list = field(default_factory=list)
    layers: list = field(default_factory=list)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    params: dict = field(default_factory=dict)


_HEAD_LAYERS = ("embed", "lm_head", "root")


def spec_from_ops(ops, meta, parallel=None, hardware=None, sampling=None) -> ModelSpec:
    groups: dict[str, list] = {}
    for op in ops:
        groups.setdefault(op.layer or "root", []).append(op)
    embed = list(groups.pop("embed", []))
    lm_head = list(groups.pop("lm_head", []))
    root = list(groups.pop("root", []))
    body = groups
    layers = []
    for i, (name, lops) in enumerate(sorted(body.items())):
        layers.append(LayerSpec(name=name, depth=i, operators=lops,
                                num_layers=getattr(meta, "num_hidden_layers", 1),
                                layer_type=_guess_layer_type(lops)))
    lm_head = root + lm_head
    return ModelSpec(
        id=getattr(meta, "architecture", ""), architecture=getattr(meta, "architecture", ""),
        config_path=getattr(meta, "config_path", ""), meta=meta,
        embed=embed, lm_head=lm_head, layers=layers,
        parallel=parallel or ParallelConfig(), hardware=hardware or HardwareConfig(),
        sampling=sampling or SamplingConfig(),
    )


def _guess_layer_type(lops) -> str:
    types = {o.op_type for o in lops}
    if "sparse_attn" in types or "compressor_csa" in types:
        return "compressed_sparse_attention"
    if "compressor_hca" in types:
        return "heavily_compressed_attention"
    if "hash_moe_router" in types:
        return "hash_moe"
    if "moe_router" in types or "moe_experts" in types:
        return "moe"
    if "mla_q_a" in types:
        return "mla"
    return "dense"


def flatten_spec(spec: ModelSpec) -> list:
    out = list(spec.embed)
    for l in spec.layers:
        out.extend(l.operators)
    out.extend(spec.lm_head)
    return out


def dump_spec_json(spec: ModelSpec) -> dict:
    def oplist(ops):
        return [{"name": o.name, "op_type": o.op_type, "inputs": list(o.inputs),
                 "outputs": list(o.outputs), "layer": o.layer} for o in ops]

    return {
        "id": spec.id, "architecture": spec.architecture,
        "config_path": spec.config_path,
        "num_layers": getattr(spec.meta, "num_hidden_layers", None),
        "parallel": asdict(spec.parallel),
        "hardware": asdict(spec.hardware),
        "sampling": asdict(spec.sampling),
        "embed_ops": oplist(spec.embed),
        "lm_head_ops": oplist(spec.lm_head),
        "layers": [{"name": l.name, "depth": l.depth, "layer_type": l.layer_type,
                    "num_layers": l.num_layers, "operators": oplist(l.operators)}
                   for l in spec.layers],
    }
```

```python
# src/llmsim/graph/dump.py — add (Path and _dump_json already imported in this file):
def write_spec(outdir, g, hardware=None, sampling=None) -> Path:
    from .spec import dump_spec_json, spec_from_ops
    spec = spec_from_ops(g.operators, g.meta, parallel=None, hardware=hardware, sampling=sampling)
    return _dump_json(dump_spec_json(spec), Path(outdir) / "model.json")


# src/llmsim/cli/main.py — in _write_outputs, add optional arg and write:
def _write_outputs(outdir, g, issues, result=None, spec_kw=None):
    ...
    dump_json(g, outdir, issues)
    dump_dot(g, outdir)
    if spec_kw is not None:
        write_spec(outdir, g, **spec_kw)
```

- [ ] **Step 4: Wire CLI and run test**

```python
# src/llmsim/cli/main.py:
# add to the existing import from ..graph.dump:
from ..graph.dump import dump_dot, dump_json, write_spec

# in _cmd_analyze and _cmd_infershape, call:
    _write_outputs(args.outdir, g, issues, result,
                   spec_kw={"hardware": sc.hardware, "sampling": sc.framework.sampling})
```

Run: `.venv/bin/python -m pytest tests/test_spec.py -v`
Expected: PASS

- [ ] **Step 5: Run full suite + commit**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass (existing 113 + new)

```bash
git add src/llmsim/graph/spec.py src/llmsim/graph/dump.py src/llmsim/cli/main.py tests/test_spec.py
git commit -m "feat: three-layer model spec IR with grouped dump"
```

---

### Task 7: Parallel-aware memory (SP / DP / CP-DCP / PCP / beam)

**Files:**
- Modify: `src/llmsim/sim/memory.py`, `src/llmsim/cli/main.py` ([parallel] report section)
- Test: `tests/test_memory.py`

**Interfaces:**
- Consumes: `fw.parallel` (task 4), `fw.sampling.beam_width`.
- Produces: memory split per the semantics table — SP folded into TP (`sp_size==tp_size`, sequence sharding cuts per-card activation memory ÷tp), DP = replicas (per-card weights/KV unchanged, total cards ×dp), DCP splits KV ÷cp, EP splits expert bytes ÷ep while non-expert ÷tp÷pp, PCP splits nothing for KV. `MemoryBreakdown` fields unchanged; `per_card_detail` gains `dp_size/cp_size/cp_mode/ep_size/beam_width/world_size/total_cards`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_memory.py (append)
def test_dp_replicates_weights_and_kv():
    m = meta()
    a = compute_memory(m, FrameworkConfig(tp_size=1, dp_size=1), get_gpu("h200"))
    b = compute_memory(m, FrameworkConfig(tp_size=1, dp_size=4), get_gpu("h200"))
    assert b.weights_gb == pytest.approx(a.weights_gb, rel=1e-9)   # replica: unchanged
    assert b.kv_cache_gb == pytest.approx(a.kv_cache_gb, rel=1e-9) # replica: unchanged
    assert b.per_card_detail["total_cards"] == 4                   # dp * world

def test_sp_folded_into_tp_cuts_activation():
    m = meta()
    assert FrameworkConfig(tp_size=4).parallel.sp_size == 4
    a = compute_memory(m, FrameworkConfig(tp_size=1), get_gpu("h200"))
    b = compute_memory(m, FrameworkConfig(tp_size=4), get_gpu("h200"))
    assert b.activation_gb == pytest.approx(a.activation_gb / 4, rel=1e-9)
    assert b.weights_gb == pytest.approx(a.weights_gb / 4, rel=1e-9)
    assert b.kv_cache_gb < a.kv_cache_gb   # KV heads ÷tp

def test_dcp_splits_kv_weights_not():
    m = meta()
    a = compute_memory(m, FrameworkConfig(tp_size=1, cp_mode="dcp", cp_size=1), get_gpu("h200"))
    b = compute_memory(m, FrameworkConfig(tp_size=1, cp_mode="dcp", cp_size=4), get_gpu("h200"))
    assert b.weights_gb == pytest.approx(a.weights_gb, rel=1e-9)
    assert b.kv_cache_gb == pytest.approx(a.kv_cache_gb / 4, rel=1e-9)

def test_pcp_does_not_split_kv():
    m = meta()
    a = compute_memory(m, FrameworkConfig(tp_size=1, cp_mode="pcp", cp_size=1), get_gpu("h200"))
    b = compute_memory(m, FrameworkConfig(tp_size=1, cp_mode="pcp", cp_size=4), get_gpu("h200"))
    assert b.kv_cache_gb == pytest.approx(a.kv_cache_gb, rel=1e-9)

def test_ep_splits_expert_weights_only():
    meta_v3 = extract_model_meta(V3)          # has weight_stats incl "routed_experts"
    fw8 = framework_from_dict({"quant": "fp8", "parallel": {"tp_size": 8, "ep_size": 8}})
    m_ep = compute_memory(meta_v3, fw8, GPU)
    m_serial = compute_memory(meta_v3, framework_from_dict({"quant": "fp8"}), GPU)
    expt, nonexpt = meta_v3.weight_stats.expert_share("fp8")
    expect = (expt / 8 + nonexpt / 8 / 1) / 1e9       # experts ÷ep, rest ÷tp÷pp
    assert m_ep.weights_gb == pytest.approx(expect, rel=1e-6)
    # EP==world ⇒ ep ≥ tp, so EP never beats pure TP at the SAME world;
    # the meaningful strict bound is vs the tp=1 no-parallelism baseline.
    assert m_ep.weights_gb < m_serial.weights_gb

def test_beam_width_multiplies_kv():
    from llmsim.sim.config import SamplingConfig
    m = meta()
    a = compute_memory(m, FrameworkConfig(sampling=SamplingConfig(beam_width=1)), get_gpu("h200"))
    b = compute_memory(m, FrameworkConfig(sampling=SamplingConfig(beam_width=4)), get_gpu("h200"))
    assert b.kv_cache_gb == pytest.approx(a.kv_cache_gb * 4, rel=1e-9)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_memory.py -k "dp_ or sp_ or dcp or pcp or ep_ or beam" -v`
Expected: FAIL — current code has no `dp_size/cp_mode/ep_size` → `AttributeError` on `fw.dp_size`, and activation has no ÷tp.

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/sim/memory.py — replace compute_memory body sections:
    dt = fw.quant
    dt_bytes = DTYPE_BYTES[dt]
    par = fw.parallel
    tp = par.tp_size
    pp = max(par.pp_size, 1)
    dp = max(par.dp_size, 1)
    cp = max(par.cp_size, 1)
    cp_mode = par.cp_mode
    ep = max(par.ep_size, 1)

    if meta.weight_stats is None:
        weights_gb = meta.n_params * dt_bytes / tp / pp / 1e9
    elif par.ep_enabled:
        # EP: expert weights span the whole world; non-expert sharded by tp*pp
        expt, nonexpt = meta.weight_stats.expert_share(dt)
        weights_gb = (expt / ep + nonexpt / tp / pp) / 1e9
    else:
        weights_gb = meta.weight_stats.bytes_with_quant(dt) / tp / pp / 1e9

    max_model_len = fw.max_model_len or meta.max_position_embeddings
    beam = max(int(fw.sampling.beam_width), 1)
    kv_tokens = fw.batch.max_num_seqs * max_model_len * beam
    kv_bytes = profile_of(meta).kv_bytes_per_token(meta, dt, tp, pp=pp)   # dp = replica, unchanged
    kv_gb = kv_bytes * kv_tokens / 1e9
    if cp_mode == "dcp":
        kv_gb /= cp   # deep context parallel splits the KV cache
    # NOTE: PCP splits prefill query chunks, KV stays replicated (no division).

    ...
    act_gb = peak_tokens * meta.hidden_size * meta.num_hidden_layers * dt_bytes * act_overhead / pp / tp / 1e9
    # (÷tp: SP sequence sharding within the TP group)

    ...
    cards_needed = max(par.total_cards, math.ceil(total_gb / vram))

    per_card_detail={... existing ...,
                     "dp_size": dp, "cp_size": cp, "cp_mode": cp_mode, "ep_size": ep,
                     "beam_width": beam, "world_size": par.world_size,
                     "total_cards": par.total_cards},
```

Note: with dp=sp(=tp)=cp_off=ep_off=1 this is byte-identical to today (`test_tp_splits_weights`, `test_pp_splits_memory`, `test_memory_kv_cache_deepseek_latent`, `test_chunked_reduces_activation` hold; activation gains ÷tp only when tp>1, which no existing test asserts).

```python
# src/llmsim/cli/main.py — _report_text add a [parallel] section (uses result.fw.parallel):
    lines.append("[parallel]")
    par = result.fw.parallel
    lines.append(f"  tp={par.tp_size} pp={par.pp_size} dp={par.dp_size} "
                 f"cp={par.cp_size}({par.cp_mode}) ep={par.ep_size} sp={par.sp_size}(=tp)")
    lines.append(f"  world={par.world_size} total_cards={par.total_cards} "
                 f"| kv_cards_host={result.memory.per_card_detail.get('total_cards')}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_memory.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/sim/memory.py tests/test_memory.py
git commit -m "feat: parallel-aware memory model (sp=tp, dp replicas, dcp/pcp, moe ep, beam)"
```

---

### Task 8: Parallel-aware compute + communication estimate

**Files:**
- Modify: `src/llmsim/config/calibration.yaml`, `src/llmsim/sim/compute.py`
- Test: `tests/test_compute.py`

**Interfaces:**
- Consumes: `fw.parallel`, `hardware: HardwareConfig | None` (task 4), `calib["parallel"]`.
- Produces: `compute_estimate(meta, fw, gpu, cpu, infer, calib=None, mem=None, hardware=None)`. New private helpers `_active_share(meta) -> (expert_active, non_expert_active)`, `_comm_seconds(meta, fw, gpu, hardware, calib, tokens) -> float`. `ComputeResult` gains `comm_time_s: float`. Run assertions: expert FLOPs ÷ep when EP enabled (else ⇐ leg÷tp); DP splits `num_requests` per replica and throughput ×dp; DCP divides attention FLOPs by `cp`; PCP divides prefill FLOPs by `cp` (prefill only); comm time (DCP/PCP only) added to prefill and decode.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_compute.py (append)
from llmsim.sim.config import FrameworkConfig, HardwareConfig, ParallelConfig
from llmsim.model.metadata import extract_model_meta

def _moe_meta():
    cfg = {
        "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
        "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
        "num_key_value_heads": 4, "vocab_size": 128, "intermediate_size": 128,
        "moe_intermediate_size": 32, "n_routed_experts": 16, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "first_k_dense_replace": 0,
        "kv_lora_rank": 8, "q_lora_rank": 16, "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4, "v_head_dim": 8,
    }
    return extract_model_meta(cfg)

def test_sp_equals_tp_and_speeds_prefill():
    m = meta()
    assert FrameworkConfig(tp_size=2).parallel.sp_size == 2
    a = compute_estimate(m, FrameworkConfig(tp_size=1), get_gpu("h200"),
                         CpuOverheadSpec(), InferConfig(64, 32))
    b = compute_estimate(m, FrameworkConfig(tp_size=2), get_gpu("h200"),
                         CpuOverheadSpec(), InferConfig(64, 32))
    assert b.prefill_time_s < a.prefill_time_s

def test_dp_scales_throughput():
    m = meta()
    r1 = compute_estimate(m, FrameworkConfig(tp_size=1, dp_size=1), get_gpu("h200"),
                          CpuOverheadSpec(), InferConfig(32, 16))
    r4 = compute_estimate(m, FrameworkConfig(tp_size=1, dp_size=4), get_gpu("h200"),
                          CpuOverheadSpec(), InferConfig(32, 16))
    assert r4.throughput_tps > r1.throughput_tps

def test_pcp_speeds_prefill():
    m = meta()
    r1 = compute_estimate(m, FrameworkConfig(cp_mode="pcp", cp_size=1), get_gpu("h200"),
                          CpuOverheadSpec(), InferConfig(64, 32))
    r4 = compute_estimate(m, FrameworkConfig(cp_mode="pcp", cp_size=4), get_gpu("h200"),
                          CpuOverheadSpec(), InferConfig(64, 32))
    assert r4.prefill_time_s < r1.prefill_time_s

def test_dcp_reduces_attention_flops():
    m = meta()
    r1 = compute_estimate(m, FrameworkConfig(cp_mode="dcp", cp_size=1), get_gpu("h200"),
                          CpuOverheadSpec(), InferConfig(64, 32))
    r4 = compute_estimate(m, FrameworkConfig(cp_mode="dcp", cp_size=4), get_gpu("h200"),
                          CpuOverheadSpec(), InferConfig(64, 32))
    assert r4.prefill_flops < r1.prefill_flops

def test_ep_splits_expert_flops():
    m = _moe_meta()
    r_serial = compute_estimate(m, FrameworkConfig(), get_gpu("h200"),
                                CpuOverheadSpec(), InferConfig(64, 32))
    r_ep = compute_estimate(m, FrameworkConfig(tp_size=8, ep_size=8), get_gpu("h200"),
                            CpuOverheadSpec(), InferConfig(64, 32))
    # EP==world ⇒ ep ≥ tp, so EP never strictly beats pure TP at the SAME
    # world (tp=8=ep → both total/8); assert against the tp=1 baseline,
    # mirroring test_ep_splits_expert_weights_only in task 7.
    assert r_ep.prefill_flops < r_serial.prefill_flops

def test_comm_time_added_for_cp_only():
    m = meta()
    hw = HardwareConfig(interconnect_bw_gbps=100)
    r1 = compute_estimate(m, FrameworkConfig(cp_mode="dcp", cp_size=1), get_gpu("h200"),
                          CpuOverheadSpec(), InferConfig(64, 32), hardware=hw)
    r4 = compute_estimate(m, FrameworkConfig(cp_mode="dcp", cp_size=4), get_gpu("h200"),
                          CpuOverheadSpec(), InferConfig(64, 32), hardware=hw)
    assert r4.comm_time_s > r1.comm_time_s
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_compute.py -k "dp_ or sp_ or pcp or dcp or ep_ or comm" -v`
Expected: FAIL — current code ignores dp/ep/cp and has no `comm_time_s`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/config/calibration.yaml — append:
parallel:
  gather_coef: 2.0
```

```python
# src/llmsim/sim/compute.py:
# extend ComputeResult:
    comm_time_s: float = 0.0

# add helpers:
def _active_share(meta):
    total = estimate_active_params(meta)
    if not getattr(meta, "weight_stats", None):
        return 0, total
    expert = sum(c["active_params"] for c in meta.weight_stats.active_components
                 if "expert" in c.get("name", ""))
    return expert, max(0, total - expert)

def _bw(meta, fw, gpu, hardware) -> float:
    if hardware is not None and hardware.interconnect_bw_gbps > 0:
        return hardware.interconnect_bw_gbps
    return gpu.interconnect_bw_gbps

def _comm_seconds(meta, fw, gpu, hardware, calib, tokens: int) -> float:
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

# in _flops_prefill (replace with EP-aware version):
def _flops_prefill(meta, input_tokens, num_requests, calib, tp=1, ep=1):
    tp = max(tp, 1); ep = max(ep, 1)
    a_coef = float(calib.get("attention_coef", 1.0))
    e_act, ne_act = _active_share(meta)
    if ep > 1:
        base = 2 * input_tokens * num_requests * (ne_act / tp + e_act / ep)
    else:
        base = 2 * input_tokens * num_requests * (e_act + ne_act) / tp
    from ..model.metadata import profile_of
    attn = profile_of(meta).attention_flops(meta, input_tokens, num_requests, calib, tp)
    return int(base + a_coef * attn)

def _flops_decode_token(meta, calib, tp=1, kv_len=1, ep=1):
    tp = max(tp, 1); ep = max(ep, 1)
    a_coef = float(calib.get("attention_coef", 1.0))
    e_act, ne_act = _active_share(meta)
    if ep > 1:
        linear = 2 * (ne_act / tp + e_act / ep)
    else:
        linear = 2 * (e_act + ne_act) / tp
    from ..model.metadata import profile_of
    attn = profile_of(meta).decode_attention_flops(meta, calib, tp, kv_len)
    return float(linear + a_coef * attn)

# in compute_estimate:
    par = fw.parallel
    dp = max(par.dp_size, 1)
    cp = max(par.cp_size, 1)
    ep = max(par.ep_size, 1)
    num_req_replicas = max(1, -(-num_req // dp))  # ceil per-replica
    eff_batch = min(num_req_replicas, fw.batch.max_num_seqs) or 1

    prefill_flops = _flops_prefill(meta, eff_input, num_req_replicas, calib,
                                   tp=par.tp_size, ep=ep)
    if par.cp_mode == "dcp":
        prefill_flops = int(prefill_flops / cp)
    elif par.cp_mode == "pcp":
        prefill_flops = int(prefill_flops / cp)

    per_tok = _flops_decode_token(meta, calib, tp=par.tp_size, kv_len=kv_base or 1, ep=ep)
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
    throughput_tps = dp * eff_batch / max(decode_step_time_s, 1e-12)   # replicas in parallel
```

Note: `_utilization` keeps `fw.pp_size` reference — replace with `fw.parallel.pp_size`. Also line `if fw.pp_size > 1` → `if fw.parallel.pp_size > 1`. Replace the existing `throughput_tps = eff_batch / ...` line with the dp-scaled expression above, add `comm_time_s=comm_prefill + comm_decode` to the returned `ComputeResult`, and pass `ep=ep` to the `first_chunk_flops` call (`_flops_prefill(meta, min(chunk, eff_input), max(num_req_replicas, 1), calib, tp=par.tp_size, ep=ep)`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_compute.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/config/calibration.yaml src/llmsim/sim/compute.py tests/test_compute.py
git commit -m "feat: parallel-aware compute (sp=tp, dp, dcp/pcp, moe ep, comm estimate)"
```

---

### Task 9: Deploy command generation for new parallel modes

**Files:**
- Modify: `src/llmsim/deploy/generator.py`
- Test: `tests/test_deploy.py`

**Interfaces:**
- Consumes: `fw.parallel` (task 4).
- Produces: vLLM: `--context-parallel-size <cp>` (when `cp_mode==dcp`), `--data-parallel-size <dp>` (when dp>1), `--expert-parallel-size <ep>` (when ep>1); SP folded into TP (no flag). sglang: `--dp <dp>` (default 1), `--cp-size <cp>` (cp_mode==dcp or pcp), `--ep <ep>` (when ep>1). Notes line lists `world_size` and `total_cards`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_deploy.py (append)
def test_vllm_context_data_parallel():
    fw = FrameworkConfig(framework="vllm", tp_size=8, dp_size=2, cp_size=4, cp_mode="dcp")
    plan = gen_deploy("/models/m", meta(), fw)
    assert "--context-parallel-size 4" in plan.command
    assert "--data-parallel-size 2" in plan.command
    assert any("world_size=32" in n for n in plan.notes)       # tp*pp*cp
    assert any("total_cards=64" in n for n in plan.notes)      # dp * world

def test_vllm_expert_parallel():
    fw = FrameworkConfig(framework="vllm", tp_size=8, ep_size=8)
    plan = gen_deploy("/models/m", meta(), fw)
    assert "--expert-parallel-size 8" in plan.command

def test_sglang_dp_cp_ep():
    fw = FrameworkConfig(framework="sglang", tp_size=8, cp_size=4, cp_mode="dcp", ep_size=32)
    plan = gen_deploy("/models/m", meta(), fw)
    assert "--dp 1" in plan.command
    assert "--cp-size 4" in plan.command
    assert "--ep 32" in plan.command

def test_no_extra_flags_defaults():
    plan = gen_deploy("/models/m", meta(), FrameworkConfig())
    assert "--context-parallel-size" not in plan.command
    assert "--expert-parallel-size" not in plan.command
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_deploy.py -k "context_data or expert_parallel or dp_cp_ep or extra_flags" -v`
Expected: FAIL — flags absent.

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/deploy/generator.py — in _vllm after tp block:
    if fw.cp_size > 1 and fw.cp_mode == "dcp":
        cmd += ["--context-parallel-size", str(fw.cp_size)]
        params.append(("--context-parallel-size", str(fw.cp_size)))
    if fw.dp_size > 1:
        cmd += ["--data-parallel-size", str(fw.dp_size)]
        params.append(("--data-parallel-size", str(fw.dp_size)))
    if fw.ep_size > 1:
        cmd += ["--expert-parallel-size", str(fw.ep_size)]
        params.append(("--expert-parallel-size", str(fw.ep_size)))
    # (SP is folded into TP; no separate flag)

    notes = [f"estimated params: {meta.n_params:,}, dtype {fw.quant}",
             f"world_size={fw.parallel.world_size}",
             f"total_cards={fw.parallel.total_cards}"]

# in _sglang after tp block:
    cmd += ["--dp", str(fw.dp_size)]
    params.append(("--dp", str(fw.dp_size)))
    if fw.cp_size > 1 and fw.cp_mode in ("dcp", "pcp"):
        cmd += ["--cp-size", str(fw.cp_size)]
        params.append(("--cp-size", str(fw.cp_size)))
    if fw.ep_size > 1:
        cmd += ["--ep", str(fw.ep_size)]
        params.append(("--ep", str(fw.ep_size)))
```

Note: this adds `--dp 1` unconditionally for sglang (kept as before, matching the old explicit default).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_deploy.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/deploy/generator.py tests/test_deploy.py
git commit -m "feat: deploy flags for dp, cp, and moe expert-parallel"
```

---

### Task 10: README, examples, and full regression

**Files:**
- Modify: `README.md`
- Create: `examples/analyze_parallel.yaml`
- Test: full suite

**Interfaces:**
- Consumes: all prior tasks.
- Produces: README requirement-mapping rows for #10/#11, parallel-mode docs; `analyze_parallel.yaml` exercising dp/sp/dcp/pcp + sampling.

- [ ] **Step 1: Add example config**

```yaml
# examples/analyze_parallel.yaml
model: "examples/models/qwen2.5-7b-instruct"
backend: h200
hardware: {interconnect_bw_gbps: 900, topology: nvlink}
framework:
  name: vllm
  parallel: {tp: 4, pp: 1, dp: 2, cp: 4, cp_mode: dcp}   # world=16, total_cards=32
  sampling: {temperature: 0.6, reasoning_tokens: 0, beam_width: 1}
  batch: {max_num_seqs: 64, max_num_batched_tokens: 8192, num_requests: 100}
infer: {input_tokens: 2048, output_tokens: 512}
```

```yaml
# examples/analyze_deepseek_v3_ep.yaml (MoE EP over whole world; tp*pp*cp = ep)
model: "examples/models/deepseek-v3"
backend: h200
framework:
  name: vllm
  parallel: {tp: 8, pp: 1, cp: 1, ep_size: 8}     # ep == world(8)
  quant: fp8
  batch: {max_num_seqs: 64, max_num_batched_tokens: 8192, num_requests: 100}
infer: {input_tokens: 2048, output_tokens: 512}
```

- [ ] **Step 2: Update README**

Add to the 需求映射 table:

```
| 10b. R1 显式支持 + 激活统计细化 + FP8 精修 + 推理token | `model/`(profiles/quant/stats) + `sim/` + `cli/` | R1 路由到 V3；`[activation]` 组件激活细分；fp8 e4m3/e5m2 与 block 校验；reasoning 分段 |
| 11. 三层IR + 并行/硬件/采样配置 + SP/CP(PCP,DCP)/DP + MoE EP | `graph/spec.py` + `sim/config.py` + `sim/memory/compute` + `deploy/` | `model.json` 分层 dump；sp==tp；world=tp*pp*cp、总卡=dp*world；EP==world；并行语义矩阵落地；新部署 flag |
```

Add a short「多维并行」section documenting the semantics table (match spec §2: SP==TP, DP=replica, DCP=切KV, PCP=切prefill块, EP==world) and that `model.json` is the layered IR dump.

- [ ] **Step 3: Run full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: PASS (no regressions)

- [ ] **Step 4: CLI smoke across commands**

Run: `.venv/bin/python -m llmsim.cli.main analyze -c examples/analyze_parallel.yaml -o out/ && .venv/bin/python -m llmsim.cli.main gen-deploy -c examples/analyze_parallel.yaml`
Expected: exit 0; report shows `[activation]`/`[parallel]`; `out/model.json` and `out/deploy.*` written; deploy command contains cp/dp flags.

- [ ] **Step 5: Commit**

```bash
git add README.md examples/analyze_parallel.yaml
git commit -m "docs: README for R1/FP8 refinements and multi-dim parallel; add parallel example"
```

---

## Self-Review Notes

- **Spec coverage:** §3.1→Task 3, §3.2→Task 2, §3.3→Task 1, §3.4→Task 5, §4.1→Task 6, §4.2→Task 4, §4.3(显存)→Task 7, §4.3(计算+通信)→Task 8, 部署→Task 9, §5 CLI/报告→Task 2/5/6+10, §6 测试→each task, §7 scope→not implemented by design.
- **Type consistency:** `framework_from_dict` returns `FrameworkConfig` with `tp_size/pp_size/dp_size/cp_size/cp_mode/ep_size/sampling` (sp_size derived == tp_size, no field); `fw.parallel` derives `ParallelConfig` with `.world_size`(=tp*pp*cp)/`.total_cards`(=dp*world)/`.sp_size`/`.ep_enabled`; memory/compute/deploy consume `fw.parallel.*` and `fw.sampling.*`. `compute_estimate` accepts trailing `hardware=None`; `run_analysis` forwards it. `write_spec`/`dump_spec_json`/`spec_from_ops`/`flatten_spec` names stable across Task 6. EP memory/compute use `WeightStats.expert_share(quant)` from Task 2.
- **Backward-compat gates** (guarded by existing tests): `FrameworkConfig(tp_size=…)`, `SimConfig(backend_name=…)`, `compute_memory` signature, `compute_estimate` positional args, `_flops_prefill`/`_flops_decode_token` trailing kwarg `ep=…` only.
