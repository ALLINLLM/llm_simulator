# 项目清理与全保真恢复 实施计划（需求 18）

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 清理 HEAD 重构遗留的冗余/破损代码，恢复 DeepSeek 全保真建模与全部测试（≥157 例），使 wheel 打包完整、文档一致。

**Architecture:** spec（ModelSpec/LayerSpec 权重）是唯一权威权重来源（R18）；DeepSeek MLA/V4 装配代码移入 `model/layers/deepseek_layers.py` 注册为 layer builder；旧公式以 `WeightSpec(params=公式)`/`kind` 方式由 spec 承载，组件名/总量与旧 profile.count 逐项对齐；V32/V4 注意力压缩 FLOPs 下沉到 `AttentionOp.infer_flops`（infer-in-class，R17）。

**Tech Stack:** Python ≥3.10、pyyaml、pytest；setuptools src-layout。

**Spec:** `docs/superpowers/specs/2026-12-07-project-cleanup-design.md`

## Global Constraints

- 唯一硬依赖 `pyyaml`；不得新增运行时依赖
- spec 是权重唯一权威：删除一切 profile 公式 count / worker fallback 双路径
- 组件 kind 规范名：`embed`、`lm_head`、`layers`、`norm_final`、`mla`、`dense_ffn`、`routed_experts`、`router`、`mtp`、`indexer`、`attention`、`mhc`、`compressor_csa`、`compressor_hca`
- 数值护栏：V3 total≈682.6e9(rel 0.001)、main≈671e9(rel 0.001)、active_excl≈36.6e9(rel 0.01)、active_incl≈37.6e9(rel 0.01)；V4 total≈1.6e12(rel 0.05)、active_excl≈49e9(rel 0.03)
- 每个任务结束 `pytest` 不得出现**新增**失败（迁移期允许既有 23 个文件的既知失败）
- 提交信息风格沿用仓库惯例（feat/refactor/chore/docs/test: …）

## 背景速查（实现者必读）

- 入口链：`cli/main.py → SIMEngine → SIMWorker → resolver → extract_model_meta → meta.model_profile_cls(meta, FrameworkConfig, expand) → .graph → infer_shapes → compute_memory/compute_estimate`
- `ArchProfile.__init__(meta, framework_conf, expand)` 调 `generic_model_spec(meta, tp_size, expand)` 组装 ModelSpec；`Graph.__post_init__` 调 `spec.generate_weight_stats(meta)` 生成 `spec.weight_stats`（属性，非方法）
- builder 注册表：`llmsim/model/registry.py` 的 `_layer_registry`，现有 `"dense"`/`"moe"` 两个 builder（`model/layers/base_layer.py`）
- 旧公式已从 git 恢复并写在各任务内（来源 `git show 8f58549:src/llmsim/model/profiles/deepseek.py`）

---

### Task 1: 打包修复 — comm/config `__init__.py`

**Files:**
- Create: `src/llmsim/comm/__init__.py`
- Create: `src/llmsim/config/__init__.py`
- Test: `tests/test_packages.py`

**Interfaces:**
- Produces: `llmsim.comm`（导出 `QuantSpec, DTYPE_BYTES`）、`llmsim.config`（导出 `BatchConfig, ChunkedPrefillConfig, FrameworkConfig, HardwareConfig, InferConfig, ParallelConfig, PrefixCachingConfig, SamplingConfig, SimConfig, SpecDecodeConfig, framework_from_dict, sim_config_from_dict`）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_packages.py
def test_comm_exports():
    from llmsim.comm import QuantSpec, DTYPE_BYTES
    assert DTYPE_BYTES["fp8"] == 1.0 and QuantSpec().method == "bf16"

def test_config_exports():
    from llmsim.config import (FrameworkConfig, SimConfig, ParallelConfig,
                               framework_from_dict, sim_config_from_dict)
    assert FrameworkConfig().quant == "bf16"

def test_packages_are_regular_packages():
    import llmsim.comm, llmsim.config, pathlib
    assert (pathlib.Path(llmsim.comm.__file__).parent / "__init__.py").exists()
    assert (pathlib.Path(llmsim.config.__file__).parent / "__init__.py").exists()
```

- [ ] **Step 2: 运行确认失败** — Run: `python -m pytest tests/test_packages.py -v`；Expected: FAIL（ModuleNotFoundError）
- [ ] **Step 3: 实现**

```python
# src/llmsim/comm/__init__.py
from .quant import DTYPE_BYTES, QuantSpec

__all__ = ["DTYPE_BYTES", "QuantSpec"]
```

```python
# src/llmsim/config/__init__.py
from .config import (
    BatchConfig, ChunkedPrefillConfig, FrameworkConfig, HardwareConfig,
    InferConfig, ParallelConfig, PrefixCachingConfig, SamplingConfig,
    SimConfig, SpecDecodeConfig, framework_from_dict, sim_config_from_dict,
)

__all__ = ["BatchConfig", "ChunkedPrefillConfig", "FrameworkConfig",
           "HardwareConfig", "InferConfig", "ParallelConfig",
           "PrefixCachingConfig", "SamplingConfig", "SimConfig",
           "SpecDecodeConfig", "framework_from_dict", "sim_config_from_dict"]
```

- [ ] **Step 4: 运行通过** — Run: `python -m pytest tests/test_packages.py -v`；Expected: 3 PASS
- [ ] **Step 5: Commit** — `git add -A && git commit -m "fix: add comm/config __init__.py so find_packages ships them (wheel hole)"`

---

### Task 2: 测试桥 `tests/helpers.py`（build_graph 兼容层）

**Files:**
- Create: `tests/helpers.py`

**Interfaces:**
- Produces: `build_graph(meta, tp_size=1, expand=False) -> Graph`、`make_profile(meta, tp_size=1, expand=False) -> ArchProfile`、`spec_stats(meta, tp_size=1) -> WeightStats`（后续所有测试任务依赖这三个名字）

- [ ] **Step 1: 创建 helpers**

```python
# tests/helpers.py
"""测试桥：以 profile 为入口构建 graph / 读取 spec 权重统计（R18 后唯一路径）。"""
from __future__ import annotations

from llmsim.config.config import FrameworkConfig
from llmsim.graph.ir import Graph
from llmsim.model.metadata import ModelMeta
from llmsim.model.models import get_profile
from llmsim.model.stats import WeightStats


def make_profile(meta: ModelMeta, tp_size: int = 1, expand: bool = False):
    cls = getattr(meta, "model_profile_cls", None) or get_profile(
        {"model_type": meta.model_type, "architectures": [meta.architecture]})
    return cls(meta, FrameworkConfig(tp_size=tp_size), expand)


def build_graph(meta: ModelMeta, tp_size: int = 1, expand: bool = False) -> Graph:
    return make_profile(meta, tp_size, expand).graph


def spec_stats(meta: ModelMeta, tp_size: int = 1) -> WeightStats:
    return make_profile(meta, tp_size).spec.weight_stats
```

- [ ] **Step 2: 冒烟验证** — Run: `python -m pytest tests/test_io.py -q`；Expected: PASS（helpers 不影响现有）
- [ ] **Step 3: Commit** — `git add tests/helpers.py && git commit -m "test: add helpers bridge (build_graph/make_profile/spec_stats) replacing deleted graph.builder"`

---

### Task 3: WeightSpec kind/active/buffer + generate_weight_stats 规范化

旧公式对照（必须逐项对齐）：
- Generic 每层：attn `h*(h+2*h*kv_ratio)+h*h`；mlp `3*h*ih`（MoE: `per_expert*ex + h*ex + shared`，active 为 topk 份额）；+`2*h`（两个 norm）→ 组件 `layers`；`embed`/`norm_final` 独立
- V3 每层 mla：矩阵和 `h*ql + ql*nh*(qn+qr) + h*(kl+qr) + kl*nh*(qn+vd) + h*nh*vd` + `2h+ql+kl`（4 个 norm）
- router `h*ex`；routed_experts `(ex+shared)*3*h*mi`（active `(topk+shared)*3*h*mi`）
- scale_bytes = `q.bytes_for(params, dtype) − params*DTYPE_BYTES[dtype]`；fixed_dtype 规则：resolved dtype=="bf16" 且 quant.method!="bf16"

**Files:**
- Modify: `src/llmsim/model/layers/base_layer.py`（WeightSpec 字段、各 Layer kind、LinearLayer.op_specs weight_dims、NormLayer/RopeLayer/VocabEmbedding/ParallelLm kind、dense/moe builder kind 接线、删 moe builder 重复 qkv）
- Modify: `src/llmsim/model/modelspec.py`（generate_weight_stats 重写 + weight_specs() 公有方法 + weight_dtype_map 正规字段 + 合并重复 import）
- Test: `tests/test_layers_model.py`（重写）

**Interfaces:**
- Produces: `WeightSpec(name, dims, dtype="bf16", params=0, scale_type="per_channel", kind="", active_params=None, buffer=False)`；`ModelSpec.weight_specs()`（去重展开的 WeightSpec 迭代）；`ModelSpec.weight_stats`（属性）、`ModelSpec.weight_dtype_map`（按权重名的 dtype dict）

- [ ] **Step 1: 重写测试**

```python
# tests/test_layers_model.py
from llmsim.model.layers import (
    DecodeLayerSpec, ModelSpec, WeightSpec, ParallelSpec, LinearLayer, NormLayer,
)
from llmsim.model.layers.base_layer import VocabEmbeddingLayer


def _mini_spec() -> ModelSpec:
    ms = ModelSpec(id="z", architecture="Z")
    ms.add_embed(VocabEmbeddingLayer("embed", ["input_ids"], ["e"],
                                     weight=WeightSpec("w_embed", [100, 8], kind="embed")))
    dl = DecodeLayerSpec(name="layer0", depth=0, layer_type="dense", num_layers=2)
    dl.add(NormLayer("norm_pre", ["e"], ["p"], hidden=8))
    dl.add(LinearLayer("l0_qkv", ["p"], ["q"], op_type="qkv_proj",
                       weight=WeightSpec("w_qkv", [240, 8], kind="layers"),
                       parallel=ParallelSpec(mode="column", out_per_card=240)))
    ms.add_decode_layer(dl)
    ms.add_lm_head(LinearLayer("lm_head", ["y"], ["logits"], op_type="lm_head",
                               weight=WeightSpec("w_lm", [100, 8], kind="lm_head")))
    return ms


def test_weight_specs_lists_unique_weights():
    ws = list(_mini_spec().weight_specs())
    assert sorted(w.name for w in ws) == ["w_embed", "w_lm", "w_qkv"]


def test_ops_carry_weight_dims_and_dtype():
    ln = LinearLayer("l0_qkv", ["p"], ["q"], op_type="qkv_proj",
                     weight=WeightSpec("w_qkv", [240, 8], kind="layers"),
                     parallel=ParallelSpec(mode="column", out_per_card=240))
    (o,) = ln.op_specs()
    assert o.attrs["weight_dims"] == [240, 8] and o.attrs["weight_dtype"] == "bf16"
    assert o.infer_shapes([[2, 64, 8], [240, 8]]) == [[2, 64, 240]]
    assert o.infer_flops([[2, 64, 8], [240, 8]]) == 2 * 2 * 64 * 8 * 240


def test_weight_stats_aggregates_by_kind_and_num_layers():
    from llmsim.model.metadata import extract_model_meta
    ms = _mini_spec()
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 8, "num_attention_heads": 1,
        "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 16,
        "vocab_size": 100, "max_position_embeddings": 64,
    })
    ms.generate_weight_stats(meta)      # 裸 spec 需显式生成（Graph 路径自动调用）
    ws = ms.weight_stats
    by = {c.name: c for c in ws.components}
    assert by["embed"].params == 100 * 8
    assert by["layers"].params == (240 * 8 + 8) * 2      # qkv + norm ×num_layers
    assert by["lm_head"].params == 100 * 8
    assert ms.weight_dtype_map["w_qkv"] == "bf16"


def test_buffer_weights_excluded_from_stats():
    ms = ModelSpec(id="z", architecture="Z")
    ms.add_decode_layer(DecodeLayerSpec(name="layer0", layer_type="dense"))
    rope = __import__("llmsim.model.layers", fromlist=["RopeLayer"]).RopeLayer(
        "rot", ["pos", "q", "k"], ["q_o", "k_o"], head_dim=8, max_position_embeddings=64)
    assert rope.weight.buffer is True
    ms.decode_layers[0].add(rope)
    from llmsim.model.metadata import extract_model_meta
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 1, "hidden_size": 8, "num_attention_heads": 1,
        "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 16,
        "vocab_size": 100, "max_position_embeddings": 64,
    })
    ms.generate_weight_stats(meta)
    assert all(c.name != "rope" for c in ms.weight_stats.components)


def test_active_params_respected():
    w = WeightSpec("w", [8, 4], kind="experts")
    w.active_params = 10
    ms = ModelSpec(id="z", architecture="Z")
    dl = DecodeLayerSpec(name="layer0", layer_type="dense", num_layers=3)
    ms.add_decode_layer(dl)
    from llmsim.model.layers.base_layer import _WeightsOnlyLayer
    dl.add(_WeightsOnlyLayer("wonly", weight=[w]))
    from llmsim.model.metadata import extract_model_meta
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 1, "hidden_size": 8, "num_attention_heads": 1,
        "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 16,
        "vocab_size": 100, "max_position_embeddings": 64,
    })
    ms.generate_weight_stats(meta)
    assert ms.weight_stats.total_params == 32 * 3
    assert ms.weight_stats.active_incl_embed == 10 * 3
```

- [ ] **Step 2: 运行确认失败** — Run: `python -m pytest tests/test_layers_model.py -v`；Expected: FAIL（import/kind 不存在）
- [ ] **Step 3: 实现 base_layer.py 变更**

`WeightSpec` 增加字段（保持原字段顺序在前，dataclass 新字段带默认值）：

```python
@dataclass
class WeightSpec:
    name: str
    dims: list[int]
    dtype: str = "bf16"
    params: int = 0
    scale_type: str = "per_channel"
    kind: str = ""                # 规范组件名（embed/layers/mla/...）；空则由 kernel 推导
    active_params: int | None = None   # None → 恒等于 params
    buffer: bool = False          # True → 非参数张量（如 rope 表），不进 weight_stats
```

`LinearLayer.op_specs` 覆写（权重维度/类型进 attrs，供 R19 访存）：

```python
class LinearLayer(LayerSpec):
    # __init__ 不变……

    def op_specs(self) -> list[OperatorSpec]:
        ops = super().op_specs()
        ws = [w for w in (self.weight if isinstance(self.weight, list) else [self.weight])
              if isinstance(w, WeightSpec)]          # buffer 亦提供 dims 供访存 attrs
        if ws:
            ops[0].attrs["weight_dims"] = list(ws[0].dims)
            ops[0].attrs["weight_dtype"] = ws[0].dtype
        return ops
```

`_WeightsOnlyLayer`（权重承载、零算子；权重在 super().__init__ **之后**赋值以避免污染 inputs）：

```python
class _WeightsOnlyLayer(LayerSpec):
    """只承载 WeightSpec、不产生算子（公式权重/共享专家/MTP 等）。"""

    def __init__(self, name, *, weight=None):
        super().__init__(name=name, inputs=[], outputs=[], kernel="_weights_only")
        self.weight = weight
```

各层 kind 接线（仅列变更点）：
- `VocabEmbeddingLayer.__init__`：构造后 `weight.kind = "embed"`（weight 非 None 时）
- `ParallelLmLayer.__init__`：`weight.kind = "lm_head"`
- `NormLayer.__init__`：新增参数 `wkind="layers"`；`self.weight.kind = wkind`（weight 非 None 时）
- `RopeLayer.__init__`：构造 WeightSpec 后 `weight.buffer = True`
- `_dense_decode_layer` / `_moe_decode_layer`：qkv/o/gateup/down 权重 `WeightSpec(..., kind="layers")`；router LinearLayer 权重 `kind="layers"`；`NormLayer(..., wkind="layers")`（默认即 layers）
- `_moe_decode_layer`：**删除重复的第二个 qkv 层**（`layer{li}_qkv_proj`，op_type="matmul" 那个 LinearLayer 整块删除，仅保留 `_qkv_layer`）
- 删除 `_resid_name`（L265-266）及其在 `layers/__init__.py` 的导出；`layers/__init__.py` 头部 stale 注释（`# src/llmsim/graph/layers/__init__.py`）删除，导出列表加 `_WeightsOnlyLayer`（Task 9 依赖）

- [ ] **Step 4: 实现 modelspec.py generate_weight_stats 重写**

```python
@dataclass
class ModelSpec:
    id: str = ""
    architecture: str = ""
    config_path: str = ""
    embed: list = field(default_factory=list)
    decode_layers: list = field(default_factory=list)
    lm_head: list = field(default_factory=list)
    tensors: dict = field(default_factory=dict)
    parallel: "ParallelConfig | None" = None
    hardware: "HardwareConfig | None" = None
    sampling: "SamplingConfig | None" = None
    weight_stats: "WeightStats | None" = None
    weight_dtype_map: dict | None = None      # 按权重名（layer_dtype_summary 契约）

    # add_embed/add_lm_head/add_decode_layer/operators/_iter_weights/_add_weight_tensor 不变

    def weight_specs(self):
        """去重展开的全部 WeightSpec（折叠复制经 num_layers 在统计中体现）。"""
        for _layer, w, _times in self._iter_weights():
            if isinstance(w, WeightSpec):
                yield w
            else:
                yield from (sw for sw in w if isinstance(sw, WeightSpec))

    def generate_weight_stats(self, meta):
        """R18：spec 权威聚合。组件名 = WeightSpec.kind（规范名），active 逐权重。"""
        from .metadata import dtype_explicit, resolve_component_dtype
        from .stats import WeightComponent, WeightStats

        q = meta.quant
        per_kind: dict[str, int] = {}
        per_kind_active: dict[str, int] = {}
        dtypes: dict[str, str] = {}
        by_name: dict[str, str] = {}
        for layer, w, times in self._iter_weights():
            specs = [w] if isinstance(w, WeightSpec) else list(w)
            for sw in specs:
                if not isinstance(sw, WeightSpec) or sw.buffer:
                    continue
                kind = sw.kind or f"{layer.kernel}.{sw.name.split('.')[-1]}"
                params = sw.flat_params * times
                active = (sw.active_params if sw.active_params is not None
                          else sw.flat_params) * times
                per_kind[kind] = per_kind.get(kind, 0) + params
                per_kind_active[kind] = per_kind_active.get(kind, 0) + active
                dt = resolve_component_dtype(meta, kind, sw.dtype)
                dtypes[kind] = dt
                by_name[sw.name] = dt
                self._add_weight_tensor(sw, dt)
        comps = []
        for kind, params in sorted(per_kind.items()):
            dt = dtypes[kind]
            raw = params * DTYPE_BYTES.get(dt, 2.0)
            b = q.bytes_for(params, dt)
            comps.append(WeightComponent(
                name=kind, params=params, dtype=dt, bytes=b,
                scale_bytes=max(b - raw, 0.0),
                active_params=per_kind_active[kind],
                fixed_dtype=(dt == "bf16" and q.method != "bf16"),
                explicit_dtype=dtype_explicit(meta, kind)))
        self.weight_stats = WeightStats.build(comps, mtp_names=("mtp",),
                                              embed_params=per_kind.get("embed", 0))
        self.weight_dtype_map = by_name


def layer_dtype_summary(spec: "ModelSpec") -> dict[str, str]:
    """聚合 spec 中 WeightSpec 的 (权重名, dtype)。"""
    return spec.weight_dtype_map or {}
```

（`dump_spec_json` 不变；文件顶部合并两处 `from .layers.base_layer import ...` 为一条。）

- [ ] **Step 5: 运行** — Run: `python -m pytest tests/test_layers_model.py tests/test_packages.py -v`；Expected: 全 PASS
- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat: canonical weight kinds + active/buffer WeightSpec; spec-authoritative weight_stats"`

---

### Task 4: MixtureOfExpertsLayer 修复（崩溃 + dtype/dims/topk FLOPs）

**Files:**
- Modify: `src/llmsim/model/layers/base_layer.py`（MoE 类重写）
- Modify: `src/llmsim/model/operators/matrix_operator.py`（MatmulOperator.infer_flops topk）
- Test: `tests/test_moe_layer.py`（新建）

**Interfaces:**
- Produces: `MixtureOfExpertsLayer(name, inputs, outputs, *, num_experts, num_experts_per_tok=1, shared_experts=0, intermediate, hidden_size, weight=None, parallel=None, fused=True, weight_kind="routed_experts")`；`self.weight = [w13, w2] (+ shared×2)`；gateup/down attrs `topk`；`MatmulOperator.infer_flops *= attrs.get("topk", 1)`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_moe_layer.py
import pytest

from llmsim.model.layers.base_layer import MixtureOfExpertsLayer, WeightSpec
from llmsim.model.metadata import extract_model_meta


def layer(**over):
    kw = dict(name="moe", inputs=["x", "routing"], outputs=["y"], num_experts=8,
              num_experts_per_tok=2, intermediate=64, hidden_size=32,
              weight=WeightSpec("seed", [1], dtype="fp8"),
              parallel=None, fused=True)
    kw.update(over)
    return MixtureOfExpertsLayer(**kw)


def test_weights_are_w13_w2_with_seed_dtype():
    w = layer().weight
    names = [x.name for x in w]
    assert names == ["moe.w13.weight", "moe.w2.weight"]
    assert [x.dtype for x in w] == ["fp8", "fp8"]
    assert w[0].dims == [8, 32, 128] and w[1].dims == [8, 64, 32]


def test_active_params_topk_share_and_shared_full():
    lay = layer(shared_experts=1)
    w13, w2, s13, s2 = lay.weight
    assert w13.active_params == 2 * 32 * 128 and w2.active_params == 2 * 64 * 32
    assert s13.active_params == s13.flat_params   # shared 恒激活
    assert all(x.kind == "routed_experts" for x in lay.weight)


def test_op_specs_uses_per_weight_dtype_and_out_dims():
    ops = layer().op_specs()
    assert [o.op_type for o in ops] == ["moe_gateup", "silu_mul", "moe_down"]
    g, _act, d = ops
    assert g.attrs["weight_dtype"] == "fp8" and d.attrs["weight_dtype"] == "fp8"
    assert g.attrs["topk"] == 2 and d.attrs["topk"] == 2


def test_matmul_topk_flops():
    from llmsim.model.operators import create_operator
    o = create_operator("m", "matmul", ["x", "w"], ["y"],
                        attrs={"topk": 4, "op_type": "moe_gateup"})
    assert o.infer_flops([[2, 8, 32], [32, 16]]) == 2 * 2 * 8 * 32 * 16 * 4


def test_generic_moe_builder_graph_infers_clean():
    from helpers import build_graph
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 8, "intermediate_size": 128,
        "vocab_size": 100, "max_position_embeddings": 64,
        "num_local_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
    })
    g = build_graph(meta, tp_size=2)
    from llmsim.graph.infershape import infer_shapes
    issues = infer_shapes(g, batch=2, seq=16)
    assert [i for i in issues if i.level == "error"] == []
    types = [o.op_type for o in g.operators]
    assert types.count("qkv_proj") == 1           # 重复 qkv 已删
    assert "moe_gateup" in types and "moe_down" in types
    assert g.spec.weight_stats.total_params > 0
```

- [ ] **Step 2: 运行确认失败** — Run: `python -m pytest tests/test_moe_layer.py -v`；Expected: FAIL
- [ ] **Step 3: 实现 MoE 类**

```python
class MixtureOfExpertsLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, num_experts=0, num_experts_per_tok=1,
                 shared_experts=0, intermediate=0, hidden_size=0, weight=None,
                 parallel=None, fused=True, weight_kind="routed_experts"):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel or ParallelSpec(mode="experts"),
                         kernel="moe_experts", attrs_extra={
                             "num_experts": num_experts,
                             "num_experts_per_tok": num_experts_per_tok,
                             "num_shared_experts": shared_experts,
                             "intermediate": intermediate,
                             "hidden_size": hidden_size,
                             "fused": fused})
        dtype = getattr(weight, "dtype", "bf16") if weight is not None else "bf16"
        w13 = WeightSpec(name=f"{name}.w13.weight",
                         dims=[num_experts, hidden_size, 2 * intermediate],
                         dtype=dtype, kind=weight_kind)
        w13.active_params = num_experts_per_tok * hidden_size * 2 * intermediate
        w2 = WeightSpec(name=f"{name}.w2.weight",
                        dims=[num_experts, intermediate, hidden_size],
                        dtype=dtype, kind=weight_kind)
        w2.active_params = num_experts_per_tok * intermediate * hidden_size
        weights = [w13, w2]
        for si in range(shared_experts):
            s13 = WeightSpec(name=f"{name}.shared{si}.w13.weight",
                             dims=[shared_experts, hidden_size, 2 * intermediate],
                             dtype=dtype, kind=weight_kind)
            s2 = WeightSpec(name=f"{name}.shared{si}.w2.weight",
                            dims=[shared_experts, intermediate, hidden_size],
                            dtype=dtype, kind=weight_kind)
            weights += [s13, s2]
        self.weight = weights
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.shared_experts = shared_experts
        self.intermediate = intermediate
        self.fused = fused

    def op_specs(self) -> list[OperatorSpec]:
        attrs = {"tp": self.parallel.mode, **self.attrs_extra}
        if self.parallel.out_per_card is not None:
            attrs["out_dim_per_card"] = self.parallel.out_per_card
        if self.parallel.num_heads_per_card is not None:
            attrs["num_heads_per_card"] = self.parallel.num_heads_per_card
        if self.parallel.num_kv_heads_per_card is not None:
            attrs["num_kv_heads_per_card"] = self.parallel.num_kv_heads_per_card
        w13, w2 = self.weight[0], self.weight[1]
        gateup_out = f"{self.name}_moe_gateup_output"
        gateup = create_operator(f"{self.name}_moe_gateup", "matmul",
                                 list(self.inputs), [gateup_out], attrs)
        gateup.attrs["weight_dtype"] = w13.dtype
        gateup.attrs["weight_dims"] = list(w13.dims)
        gateup.attrs["hidden_out"] = 2 * self.intermediate
        gateup.attrs["num_experts_per_card"] = self.parallel.out_per_card or self.num_experts
        gateup.attrs["topk"] = self.num_experts_per_tok
        gateup.attrs["op_type"] = "moe_gateup"
        act_out = f"{self.name}_moe_activation"
        act = create_operator(f"{self.name}_moe_activation", "silu_mul",
                              [gateup_out], [act_out], {})
        down = create_operator(f"{self.name}_moe_down", "matmul",
                               [act_out], list(self.outputs), attrs)
        down.attrs["weight_dtype"] = w2.dtype
        down.attrs["weight_dims"] = list(w2.dims)
        down.attrs["hidden_out"] = self.weight[1].dims[2]
        down.attrs["num_experts_per_card"] = self.parallel.out_per_card or self.num_experts
        down.attrs["topk"] = self.num_experts_per_tok
        down.attrs["op_type"] = "moe_down"
        return [gateup, act, down]
```

`MatmulOperator.infer_flops` 追加 topk 因子（BmmOperator 不动）：

```python
class MatmulOperator(BmmOperator):
    kernel: str = "matmul"

    def infer_flops(self, in_shapes, ctx=None):
        f = super().infer_flops(in_shapes, ctx)
        return f * int(self.attrs.get("topk") or 1)
```

- [ ] **Step 4: 运行** — Run: `python -m pytest tests/test_moe_layer.py tests/test_layers_model.py -v`；Expected: 全 PASS
- [ ] **Step 5: Commit** — `git add -A && git commit -m "fix: MoE layer carries w13/w2 with dtype/dims/topk-aware flops; drop dup qkv in moe builder"`

---

### Task 5: Operator 清理（infer_memory 权重项、删 register_op/Operator 别名）

**Files:**
- Modify: `src/llmsim/model/operators/base_operator.py`（删 `Operator = OperatorSpec`、删 `register_op()`）
- Modify: `src/llmsim/model/operators/matrix_operator.py`（MatmulOperator.infer_memory）
- Modify: `src/llmsim/model/operators/common_operator.py`（删 `import copy`）
- Modify: `src/llmsim/model/operators/__init__.py`（删 `Operator` 导出）
- Test: `tests/test_operator_base.py`（重写）

- [ ] **Step 1: 重写测试**

```python
# tests/test_operator_base.py
import pytest

from llmsim.model.operators import create_operator, OperatorSpec
from llmsim.model.operators.base_operator import (
    MatmulOperator, BmmOperator, AttentionOp, MoEOp, NormOp, ActivationOp, IoOp,
)


def test_op_type_property_and_alias_removed():
    o = create_operator("layer0_qkv", "matmul", inputs=["x_pre"], outputs=["qkv"],
                        attrs={"op_type": "qkv_proj"}, layer="layer0")
    assert isinstance(o, OperatorSpec)
    assert o.op_type == "qkv_proj" and o.ops_dtype == "matmul"
    import llmsim.model.operators as ops_pkg
    assert not hasattr(ops_pkg, "Operator")
    import llmsim.model.operators.base_operator as bo
    assert not hasattr(bo, "register_op")


def test_op_type_falls_back_to_ops_dtype():
    assert create_operator("x", "activation", ["a"], ["b"]).op_type == "activation"


def test_factory_unknown_category_raises():
    with pytest.raises(ValueError):
        create_operator("x", "nope")


def test_default_memory_is_read_write_traffic():
    o = create_operator("s", "activation", ["a"], ["b"])
    assert o.infer_memory([[2, 64, 128]], ["bf16"], [[2, 64, 128]], ["bf16"]) \
        == 2 * 64 * 128 * 2.0 * 2


def test_matmul_memory_includes_weight_traffic():
    o = create_operator("m", "matmul", ["a"], ["b"],
                        attrs={"weight_dims": [128, 64], "weight_dtype": "fp8"})
    assert o.infer_memory([[2, 64, 128]], ["bf16"], [[2, 64, 64]], ["bf16"]) \
        == 2 * 64 * 128 * 2.0 + 2 * 64 * 64 * 2.0 + 128 * 64 * 1.0


def test_abstract_methods_raise_on_base():
    with pytest.raises(TypeError):
        OperatorSpec("x", "matmul")
```

- [ ] **Step 2: 运行确认失败** — Run: `python -m pytest tests/test_operator_base.py -v`；Expected: FAIL（别名仍在 / memory 无权重项）
- [ ] **Step 3: 实现**

base_operator.py：删除 L96 `Operator = OperatorSpec`、删除 L121-125 `register_op()`。
matrix_operator.py 增加：

```python
class MatmulOperator(BmmOperator):
    kernel: str = "matmul"

    def infer_flops(self, in_shapes, ctx=None):
        f = super().infer_flops(in_shapes, ctx)
        return f * int(self.attrs.get("topk") or 1)

    def infer_memory(self, in_shapes, in_dtypes, out_shapes, out_dtypes) -> int:
        total = super().infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)
        wdims = self.attrs.get("weight_dims")
        if wdims:
            n = 1
            for d in wdims:
                n *= int(d)
            total += int(n * DTYPE_BYTES.get(self.attrs.get("weight_dtype") or "bf16", 2.0))
        return int(total)
```

（Task 4 中 MatmulOperator 已加 topk flops；此处合并到同一类定义，勿重复定义。）operators/__init__.py：删 `Operator,` 导出行与 import；common_operator.py 删 `import copy`。
- [ ] **Step 4: 运行** — Run: `python -m pytest tests/test_operator_base.py tests/test_moe_layer.py -v`；Expected: 全 PASS
- [ ] **Step 5: Commit** — `git add -A && git commit -m "refactor: matmul weight traffic in infer_memory; drop dead register_op/Operator alias"`

---

### Task 6: sim / worker / engine / io 清理 + 签名迁移

**Files:**
- Modify: `src/llmsim/sim/memory.py:45-46`（None-guard → raise）
- Modify: `src/llmsim/sim/compute.py`（删 `_active_share` 与 `estimate_active_params` import；合并 dcp/pcp；answer_tokens 同值分支）
- Modify: `src/llmsim/sim/__init__.py`（删 config 再导出垫片）
- Modify: `src/llmsim/worker/worker.py`（去重 import、删 `_spec_carried_weight_stats` 与注释行、局部 import 上移）
- Modify: `src/llmsim/engine.py`（`write_outputs()` 无参）
- Modify: `src/llmsim/util/io.py`（删 `try_import_torch`、`model.pop("model_profile", None)` 行、`importlib` import）
- Test: `tests/test_engine.py`、`tests/test_compute.py`、`tests/test_memory.py`（重写）

**Interfaces:**
- Produces: `SIMEngine.write_outputs() -> int`；`compute_estimate(archprofile_obj, meta, fw, gpu, cpu, infer, calib=None, mem=None, hardware=None)`；`compute_memory(archprofile_obj, meta, fw, gpu, calib=None)`（均不变，测试改为传 profile）

- [ ] **Step 1: 重写三个测试文件**

```python
# tests/test_engine.py
import json
from pathlib import Path

from helpers import spec_stats
from llmsim.backends import get_gpu, CpuOverheadSpec
from llmsim.cli.main import main
from llmsim.config.config import InferConfig, SimConfig
from llmsim.graph.infershape import ValidationIssue
from llmsim.model.metadata import extract_model_meta
from llmsim.util.io import (AnalysisResult, analysis_to_dict, issue_levels,
                            report_text)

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


def test_report_text_has_weights_section():
    meta = extract_model_meta(V3)
    fw = SimConfig(backend_name="h200").framework
    fw.quant = meta.quant.method
    gpu = get_gpu("h200")
    prof = meta.model_profile_cls(meta, fw, False)
    from llmsim.sim.memory import compute_memory
    from llmsim.sim.compute import compute_estimate
    mem = compute_memory(prof, meta, fw, gpu)
    comp = compute_estimate(prof, meta, fw, gpu, CpuOverheadSpec(), InferConfig(32, 16))
    res = AnalysisResult(meta=meta, archprofile_obj=prof, gpu=gpu, fw=fw,
                         memory=mem, compute=comp, warnings=[])
    text = report_text(res)
    assert "[weights]" in text and "active_excl_embed" in text
    assert "weights" in analysis_to_dict(res)["model"]


def test_cli_analyze_deepseek_v3_example(tmp_path):
    cfg = Path("examples/analyze_deepseek_v3.yaml")
    out = tmp_path / "v3"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    payload = json.loads((out / "report.json").read_text())
    text = (out / "report.txt").read_text()
    graph = json.loads((out / "graph.json").read_text())
    assert payload["framework"]["quant"] == "fp8"
    assert "excl embed" in text and "36," in text
    assert any(op["name"] == "mla_q_a" for op in graph["operators"])
    assert spec_stats(extract_model_meta(V3)).total_params == \
        payload["model"]["weights"]["total_params"]


def test_analyze_mixed_dtype_smoke(tmp_path, capsys):
    cfg = Path("examples/analyze_mixed_dtype.yaml")
    out = tmp_path / "md"
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    assert "[weights]" in capsys.readouterr().out
    assert "fp8_e4m3" in (out / "report.txt").read_text()


def test_issue_levels():
    counts = issue_levels([ValidationIssue("error", "a", "m"),
                           ValidationIssue("info", "b", "n")])
    assert counts["error"] == 1 and counts["info"] == 1 and counts["warn"] == 0
```

```python
# tests/test_compute.py
import pytest

from helpers import make_profile
from llmsim.backends import get_gpu, CpuOverheadSpec
from llmsim.config.config import (FrameworkConfig, HardwareConfig, InferConfig,
                                  SamplingConfig, SpecDecodeConfig, PrefixCachingConfig)
from llmsim.model.metadata import extract_model_meta, ModelMeta
from llmsim.sim.compute import compute_estimate


def profile(**over):
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
           "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
           "num_key_value_heads": 4, "head_dim": 16, "intermediate_size": 512,
           "vocab_size": 1000, "max_position_embeddings": 1024}
    cfg.update(over)
    return make_profile(extract_model_meta(cfg))


def est(prof, fw=None, infer=None, **kw):
    return compute_estimate(prof, prof.meta, fw or FrameworkConfig(), get_gpu("h200"),
                            CpuOverheadSpec(), infer or InferConfig(32, 16), **kw)


def test_basic_result_positive():
    r = est(profile(), InferConfig(64, 32))
    assert r.ttft_s > 0 and r.tpot_ms > 0 and r.throughput_tps > 0 and r.prefill_flops > 0


def test_faster_gpu_faster():
    fw = FrameworkConfig()
    p = profile()
    from llmsim.backends import get_gpu as gg
    r1 = compute_estimate(p, p.meta, fw, gg("h200"), CpuOverheadSpec(), InferConfig(32, 16))
    r2 = compute_estimate(p, p.meta, fw, gg("b200"), CpuOverheadSpec(), InferConfig(32, 16))
    assert r2.prefill_time_s < r1.prefill_time_s


def test_cpu_overhead_adds():
    p = profile()
    r1 = compute_estimate(p, p.meta, FrameworkConfig(), get_gpu("h200"),
                          CpuOverheadSpec(us_per_token_cpu=0.01), InferConfig(32, 16))
    r2 = compute_estimate(p, p.meta, FrameworkConfig(), get_gpu("h200"),
                          CpuOverheadSpec(us_per_token_cpu=100.0), InferConfig(32, 16))
    assert r2.tpot_ms > r1.tpot_ms or r2.throughput_tps <= r1.throughput_tps


def test_spec_decode_speedup():
    p = profile()
    base = est(p)
    sp = FrameworkConfig(spec_decode=SpecDecodeConfig(enabled=True, num_spec_tokens=4,
                                                      draft_hit_rate=0.9))
    assert est(p, sp, InferConfig(32, 64)).tpot_ms < base.tpot_ms


def test_prefix_caching_reduces_prefill():
    p = profile()
    pc = FrameworkConfig(prefix_caching=PrefixCachingConfig(enabled=True,
                                                            prefix_hit_ratio=0.5))
    assert est(p, pc, InferConfig(64, 16)).prefill_time_s < est(p, InferConfig(64, 16)).prefill_time_s


def test_tp_reduces_time_and_scales_prefill():
    p = profile()
    r1 = est(p, FrameworkConfig(tp_size=1), InferConfig(64, 32))
    r2 = est(p, FrameworkConfig(tp_size=2), InferConfig(64, 32))
    assert r2.prefill_time_s < r1.prefill_time_s
    assert r2.prefill_flops < r1.prefill_flops and r2.ttft_s < r1.ttft_s


def test_reasoning_tokens_add_to_prefill():
    p = profile()
    fw = FrameworkConfig(sampling=SamplingConfig(reasoning_tokens=64, system_tokens=8))
    rs = est(p, fw, InferConfig(32, 16))
    assert rs.prefill_time_s > est(p, InferConfig(32, 16)).prefill_time_s
    assert rs.reasoning_tokens == 64 and rs.answer_tokens == 16


def test_moe_decode_flops_bounded_by_active():
    p = profile(num_local_experts=4, num_experts_per_tok=2, moe_intermediate_size=128)
    r = est(p)
    dense = est(profile())
    assert r.decode_flops_per_token < dense.decode_flops_per_token


def test_sp_dp_cp_ep_parallelism():
    p = profile()
    assert FrameworkConfig(tp_size=2).parallel.sp_size == 2
    r1 = est(p, FrameworkConfig(tp_size=1), InferConfig(64, 32))
    r2 = est(p, FrameworkConfig(tp_size=2), InferConfig(64, 32))
    assert r2.prefill_time_s < r1.prefill_time_s
    r1 = est(p, FrameworkConfig(tp_size=1, dp_size=1), InferConfig(32, 16))
    r4 = est(p, FrameworkConfig(tp_size=1, dp_size=4), InferConfig(32, 16))
    assert r4.throughput_tps > r1.throughput_tps
    r1 = est(p, FrameworkConfig(cp_mode="pcp", cp_size=1), InferConfig(64, 32))
    r4 = est(p, FrameworkConfig(cp_mode="pcp", cp_size=4), InferConfig(64, 32))
    assert r4.prefill_time_s < r1.prefill_time_s
    r1 = est(p, FrameworkConfig(cp_mode="dcp", cp_size=1), InferConfig(64, 32))
    r4 = est(p, FrameworkConfig(cp_mode="dcp", cp_size=4), InferConfig(64, 32))
    assert r4.prefill_flops < r1.prefill_flops


def test_ep_splits_expert_flops():
    p = profile(num_hidden_layers=2, hidden_size=64, num_attention_heads=4,
                num_key_value_heads=4, intermediate_size=128, moe_intermediate_size=32,
                n_routed_experts=16, n_shared_experts=1, num_experts_per_tok=2,
                first_k_dense_replace=0, kv_lora_rank=8, q_lora_rank=16,
                qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8,
                architectures=["DeepseekV3ForCausalLM"], model_type="deepseek_v3")
    serial = est(p, FrameworkConfig(tp_size=1), InferConfig(64, 32))
    ep = est(p, FrameworkConfig(tp_size=8, ep_size=8), InferConfig(64, 32))
    assert ep.prefill_flops < serial.prefill_flops


def test_comm_time_added_for_cp_only():
    p = profile()
    hw = HardwareConfig(interconnect_bw_gbps=100)
    r1 = est(p, FrameworkConfig(cp_mode="dcp", cp_size=1), InferConfig(64, 32), hardware=hw)
    r4 = est(p, FrameworkConfig(cp_mode="dcp", cp_size=4), InferConfig(64, 32), hardware=hw)
    assert r4.comm_time_s > r1.comm_time_s


def test_graph_flops_matches_hand_formula():
    from llmsim.graph.infershape import compute_flops_graph
    prof = make_profile(extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 16, "intermediate_size": 512,
        "vocab_size": 1000, "max_position_embeddings": 512,
    }))
    g = prof.graph
    fl = compute_flops_graph(g, tokens=64)
    s, h = 64, 128
    qkv = 2 * s * h * ((8 + 2 * 8) * 16)
    o = 2 * s * h * (8 * 16)
    gu = 2 * s * h * (2 * 512)
    dd = 2 * s * 512 * h
    lm = 2 * s * h * 1000
    attn = 2 * (4 * s * s * 8 * 16)
    expect = 2 * (qkv + o + gu + dd) + lm + attn
    assert fl == pytest.approx(expect, rel=0.02)


def test_compute_decode_uses_graph_flops_avg_kv(monkeypatch):
    import llmsim.sim.compute as cm
    calls = []

    def fake(graph, tokens, kv_len=None, tp=1, ep=1, calib=None):
        calls.append((tokens, kv_len))
        return 500.0

    monkeypatch.setattr(cm, "_graph_flops", fake)
    r = est(profile(), InferConfig(8, 4))
    assert r.decode_flops_per_token == pytest.approx(500.0)
    assert (1, 8 + 4 // 2) in calls
```

```python
# tests/test_memory.py
import pytest

from helpers import make_profile
from llmsim.backends import GPUSpec, get_gpu
from llmsim.config.config import (BatchConfig, ChunkedPrefillConfig, FrameworkConfig,
                                  SamplingConfig, framework_from_dict)
from llmsim.model.metadata import extract_model_meta, ModelMeta
from llmsim.sim.memory import compute_memory, load_calibration

GPU = GPUSpec(name="h200", tflops_bf16=989.0, tflops_fp16=989.0,
              mem_bw_gbps=3350.0, vram_per_card_gb=141.0)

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


def profile(**over):
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
           "num_hidden_layers": 4, "hidden_size": 256, "num_attention_heads": 8,
           "num_key_value_heads": 4, "head_dim": 32, "intermediate_size": 1024,
           "vocab_size": 2000, "max_position_embeddings": 512}
    cfg.update(over)
    return make_profile(extract_model_meta(cfg))


def mem(prof, fw=None):
    return compute_memory(prof, prof.meta, fw or FrameworkConfig(), GPU)


def test_weights_scale():
    m = mem(profile())
    assert m.weights_gb > 0 and m.kv_cache_gb > 0


def test_tp_pp_split_weights_kv():
    p = profile()
    m1, m4 = mem(p, FrameworkConfig(tp_size=1)), mem(p, FrameworkConfig(tp_size=4))
    assert m4.weights_gb < m1.weights_gb and m4.kv_cache_gb < m1.kv_cache_gb
    a, b = mem(p, FrameworkConfig(pp_size=1)), mem(p, FrameworkConfig(pp_size=2))
    assert b.weights_gb < a.weights_gb and b.kv_cache_gb < a.kv_cache_gb


def test_chunked_reduces_activation():
    p = profile()
    a = mem(p, FrameworkConfig(chunked_prefill=ChunkedPrefillConfig(enabled=False)))
    b = mem(p, FrameworkConfig(chunked_prefill=ChunkedPrefillConfig(
        enabled=True, chunk_size_tokens=256)))
    assert b.activation_gb < a.activation_gb


def test_cards_needed():
    p = profile()
    fw = FrameworkConfig(batch=BatchConfig(max_num_seqs=4, num_requests=4),
                         chunked_prefill=ChunkedPrefillConfig(enabled=True,
                                                              chunk_size_tokens=128))
    m = mem(p, fw)
    assert m.fits_single is True and m.cards_needed == 1


def test_calibration_loads():
    c = load_calibration()
    assert "utilization" in c and "dtype_bytes" in c


def test_dp_replicates_and_sp_folds_into_tp():
    p = profile()
    a = mem(p, FrameworkConfig(tp_size=1, dp_size=1))
    b = mem(p, FrameworkConfig(tp_size=1, dp_size=4))
    assert b.weights_gb == pytest.approx(a.weights_gb, rel=1e-9)
    assert b.per_card_detail["total_cards"] == 4
    a = mem(p, FrameworkConfig(tp_size=1))
    b = mem(p, FrameworkConfig(tp_size=4))
    assert b.activation_gb == pytest.approx(a.activation_gb / 4, rel=1e-9)
    assert b.kv_cache_gb < a.kv_cache_gb


def test_dcp_splits_kv_pcp_not():
    p = profile()
    a = mem(p, FrameworkConfig(tp_size=1, cp_mode="dcp", cp_size=1))
    b = mem(p, FrameworkConfig(tp_size=1, cp_mode="dcp", cp_size=4))
    assert b.kv_cache_gb == pytest.approx(a.kv_cache_gb / 4, rel=1e-9)
    a = mem(p, FrameworkConfig(tp_size=1, cp_mode="pcp", cp_size=1))
    b = mem(p, FrameworkConfig(tp_size=1, cp_mode="pcp", cp_size=4))
    assert b.kv_cache_gb == pytest.approx(a.kv_cache_gb, rel=1e-9)


def test_memory_uses_checkpoint_fp8_by_default():
    prof = make_profile(extract_model_meta(V3))
    fw = framework_from_dict({})
    fw.quant = prof.meta.quant.method
    m = mem(prof, fw)
    ws = prof.spec.weight_stats
    assert m.weights_gb == pytest.approx(
        ws.bytes_with_quant("fp8") / fw.tp_size / fw.pp_size / 1e9, rel=1e-6)
    assert m.per_card_detail["dtype_bytes"] == 1.0


def test_memory_kv_cache_deepseek_latent():
    prof = make_profile(extract_model_meta(V3))
    fw = framework_from_dict({"quant": "fp8"})
    m = mem(prof, fw)
    expect = (512 + 64) * 61 * 1.0 * fw.batch.max_num_seqs \
        * prof.meta.max_position_embeddings / 1e9
    assert m.kv_cache_gb == pytest.approx(expect)
    assert m.per_card_detail["kv_bytes_per_token"] == pytest.approx((512 + 64) * 61 * 1.0)


def test_ep_splits_expert_weights_only():
    prof = make_profile(extract_model_meta(V3))
    fw8 = framework_from_dict({"quant": "fp8", "parallel": {"tp_size": 8, "ep_size": 8}})
    m_ep = mem(prof, fw8)
    m_serial = mem(prof, framework_from_dict({"quant": "fp8"}))
    expt, nonexpt = prof.spec.weight_stats.expert_share("fp8")
    expect = (expt / 8 + nonexpt / 8 / 1) / 1e9
    assert m_ep.weights_gb == pytest.approx(expect, rel=1e-6)
    assert m_ep.weights_gb < m_serial.weights_gb


def test_beam_width_multiplies_kv_and_traffic_exposed():
    p = profile()
    a = mem(p, FrameworkConfig(sampling=SamplingConfig(beam_width=1)))
    b = mem(p, FrameworkConfig(sampling=SamplingConfig(beam_width=4)))
    assert b.kv_cache_gb == pytest.approx(a.kv_cache_gb * 4, rel=1e-9)
    prof = make_profile(extract_model_meta(V3))
    assert mem(prof, framework_from_dict({"quant": "fp8"})).traffic_gb >= 0
```

- [ ] **Step 2: 运行确认失败** — Run: `python -m pytest tests/test_engine.py tests/test_compute.py tests/test_memory.py -v`；Expected: FAIL（engine 仍无 report_text 导出、compute 签名不匹配等）
- [ ] **Step 3: 实现 src 变更**

memory.py L45-46 替换：

```python
    ws = archprofile_obj.spec.weight_stats
    if ws is None:
        raise ValueError("spec.weight_stats missing: Graph.__post_init__ must "
                         "generate weight stats before compute_memory")
    if par.ep_enabled:
        expt, nonexpt = ws.expert_share(dt)
        weights_gb = (expt / ep + nonexpt / tp / pp) / 1e9
    else:
        weights_gb = ws.bytes_with_quant(dt) / tp / pp / 1e9
```

compute.py：
- 删除 `_active_share`（L40-46）与 import 中的 `estimate_active_params`
- L132-135 合并：

```python
    if par.cp_mode in ("dcp", "pcp"):
        prefill_flops = int(prefill_flops / cp)
```

- L119 改为 `answer_tokens = output_tokens`

sim/__init__.py 全文替换：

```python
from .compute import ComputeResult, compute_estimate
from .memory import MemoryBreakdown, compute_memory, load_calibration

__all__ = ["ComputeResult", "compute_estimate", "MemoryBreakdown",
           "compute_memory", "load_calibration"]
```

worker/worker.py：
- 删除 L9（重复 `load_calibration` import）与 L33 注释行
- `build_and_infer` 中局部 import 移至文件顶部：`from llmsim.model.models.base import create_archprofile_obj`
- `run_analysis` 删除 `_spec_carried_weight_stats` 调用与该方法整体，替换为：

```python
    def run_analysis(self) -> AnalysisResult:
        memory = compute_memory(self.archprofile_obj, self.meta, self.sc.framework,
                                self.gpu, self.calib)
        compute = compute_estimate(self.archprofile_obj, self.meta, self.sc.framework,
                                   self.gpu, self.sc.cpu, self.sc.infer, self.calib,
                                   mem=memory, hardware=self.sc.hardware)
        warnings: list[str] = []
        if not memory.fits_single:
            warnings.append(f"memory {memory.total_gb:.1f}GB > card "
                            f"{memory.vram_per_card_gb:.1f}GB; "
                            f"need >= {memory.cards_needed} cards")
        return AnalysisResult(meta=self.meta, archprofile_obj=self.archprofile_obj,
                              gpu=self.gpu, fw=self.sc.framework, memory=memory,
                              compute=compute, warnings=warnings)
```

engine.py：`def write_outputs(self):`（删参数），方法体内 `outdir = Path(self.outdir)` 已有。

io.py：删除 `try_import_torch` 函数与 `import importlib`；删除 `analysis_to_dict` 中 `model.pop("model_profile", None)` 行。
- [ ] **Step 4: 运行** — Run: `python -m pytest tests/test_engine.py tests/test_compute.py tests/test_memory.py tests/test_io.py -v`；Expected: 全 PASS（test_cli 尚未迁移，可暂失败）
- [ ] **Step 5: Commit** — `git add -A && git commit -m "refactor: sim/worker/engine cleanup; spec-only weight stats; tests on profile API"`

---

### Task 7: metadata / models / modelspec 清理

**Files:**
- Modify: `src/llmsim/model/metadata.py`（删 `estimate_num_params`/`estimate_active_params`/`get_profile` 透传；`extract_model_meta` 内直接 `from .models import get_profile as _get`）
- Modify: `src/llmsim/model/__init__.py`（导出去掉 estimates）
- Modify: `src/llmsim/model/models/__init__.py`（删模块级 `profile_for`）
- Modify: `src/llmsim/model/models/base.py`（删 `infer_rules`、`attention_flops`、`decode_attention_flops`；`create_archprofile_obj` 注释更新）
- Modify: `src/llmsim/model/models/generic.py`（显式 import，去 wildcard；删未用 import）
- Test: `tests/test_metadata.py`、`tests/test_profiles_generic.py`、`tests/test_profiles_r1.py`（重写）

- [ ] **Step 1: 重写测试**

```python
# tests/test_metadata.py
import pytest

from helpers import spec_stats
from llmsim.model.metadata import dtype_from_config, extract_model_meta

LLAMA = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32,
    "num_key_value_heads": 8, "intermediate_size": 11008,
    "vocab_size": 32000, "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16", "head_dim": 128,
}


def test_basic_meta():
    m = extract_model_meta(LLAMA)
    assert m.architecture == "LlamaForCausalLM"
    assert m.num_hidden_layers == 32 and m.num_key_value_heads == 8
    assert m.head_dim == 128 and m.dtype == "bf16" and not m.is_moe
    assert m.model_profile_cls is not None


def test_gqa_head_dim_fallback():
    cfg = dict(LLAMA); cfg.pop("head_dim"); cfg.pop("num_key_value_heads")
    m = extract_model_meta(cfg)
    assert m.num_key_value_heads == 32 and m.head_dim == 4096 // 32


def test_missing_required_raises():
    with pytest.raises(ValueError):
        extract_model_meta({"model_type": "llama"})


def test_moe_meta():
    cfg = dict(LLAMA)
    cfg.update({"num_local_experts": 8, "num_experts_per_tok": 2,
                "moe_intermediate_size": 1408, "num_shared_experts": 0})
    m = extract_model_meta(cfg)
    assert m.is_moe and m.num_experts == 8 and m.num_experts_per_tok == 2


def test_quant_dtype():
    assert dtype_from_config({"quantization_config": {"quant_method": "awq"}}) == "int4"
    assert dtype_from_config({"torch_dtype": "float16"}) == "fp16"
    assert dtype_from_config({"quantization_config": {"quant_method": "fp8"}}) == "fp8"
    assert dtype_from_config({}) == "bf16"


def test_params_dense_sanity():
    assert 5.5e9 < spec_stats(extract_model_meta(LLAMA)).total_params < 6.9e9


def test_params_moe_less_than_dense_and_active_less():
    dense = spec_stats(extract_model_meta(LLAMA))
    moe_cfg = dict(LLAMA)
    moe_cfg.update({"num_local_experts": 2, "num_experts_per_tok": 2,
                    "moe_intermediate_size": 11008 // 4})
    moe = spec_stats(extract_model_meta(moe_cfg))
    assert moe.total_params < dense.total_params
    assert moe.active_excl_embed < moe.total_params
```

```python
# tests/test_profiles_generic.py
from helpers import make_profile, spec_stats
from llmsim.model.metadata import extract_model_meta
from llmsim.model.models import get_profile
from llmsim.model.operators import create_operator

LLAMA = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32,
    "num_key_value_heads": 8, "intermediate_size": 11008,
    "vocab_size": 32000, "max_position_embeddings": 4096, "head_dim": 128,
}


def test_generic_profile_selected():
    assert get_profile(LLAMA).family == "generic"


def test_generic_spec_stats_are_authoritative():
    meta = extract_model_meta(LLAMA)
    prof = make_profile(meta)
    ws = prof.spec.weight_stats
    names = {c.name for c in ws.components}
    assert {"embed", "layers", "norm_final", "lm_head"} <= names
    assert ws.total_params > 0


def test_generic_kv_cache_formula():
    meta = extract_model_meta(LLAMA)
    prof = make_profile(meta)
    assert prof.kv_bytes_per_token(meta, "bf16", tp=2, pp=1) == 2.0 * 32 * 4 * 128 * 2.0


def test_unknown_deepseek_variant_falls_back():
    assert get_profile(dict(LLAMA, model_type="deepseek_v9")).family == "generic"


def test_attention_flops_infer_in_class():
    # L*4*n_req*s^2*nh*dh：L 由 attrs num_layers 折叠，tp 由 compute_flops_graph 除
    op = create_operator("attn", "attention", ["q"], ["c"],
                         attrs={"op_type": "attn", "num_heads": 32, "head_dim": 128,
                                "num_layers": 32})
    s, n_req = 64, 2
    assert op.infer_flops([[1, s, 1]], ctx={"tokens": s}) == 4 * s * s * 32 * 128
    assert op.infer_flops([[1, s, 1]], ctx={"kv_len": 8}) == 4 * 1 * 8 * 32 * 128
```

```python
# tests/test_profiles_r1.py
from helpers import spec_stats
from llmsim.model.metadata import extract_model_meta
from llmsim.model.models import get_profile

R1 = {
    "architectures": ["DeepseekR1"], "model_type": "deepseek_r1",
    "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
    "vocab_size": 128, "intermediate_size": 128, "kv_lora_rank": 8,
    "q_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4,
    "v_head_dim": 8, "n_routed_experts": 4, "first_k_dense_replace": 0,
}


def test_r1_routes_to_v3_profile():
    assert get_profile(R1).family == "deepseek_v3"


def test_r1_flash_routes_to_v3_profile():
    assert get_profile({"model_type": "deepseek_r1_flash",
                        "architectures": ["DeepseekR1Flash"]}).family == "deepseek_v3"


def test_r1_extract_meta_reasoning_type():
    m = extract_model_meta(R1)
    assert m.reasoning_type == "r1" and m.arch_family == "deepseek_v3"
    assert spec_stats(m).total_params > 0


def test_r1_flash_reasoning_type_inferred():
    m = extract_model_meta(dict(R1, model_type="deepseek_r1_flash"))
    assert m.reasoning_type == "r1_flash" and m.arch_family == "deepseek_v3"


def test_boolean_reasoning_true_ignored_and_inferred():
    assert extract_model_meta(dict(R1, reasoning=True)).reasoning_type == "r1"
```

- [ ] **Step 2: 运行确认失败** — Run: `python -m pytest tests/test_metadata.py tests/test_profiles_generic.py tests/test_profiles_r1.py -v`；Expected: FAIL（attention attrs num_layers 未实现等）
- [ ] **Step 3: 实现**
  - metadata.py：删 L151-153 `get_profile`、L223-230 两个 estimate 函数；L196 改 `from .models import get_profile as _get` 后调用
  - model/__init__.py：

```python
from .metadata import ModelMeta, dtype_from_config, extract_model_meta

__all__ = ["ModelMeta", "extract_model_meta", "dtype_from_config"]
```

  - models/__init__.py：删 L32-35 `profile_for`
  - base.py：删 `infer_rules`/`attention_flops`/`decode_attention_flops`（L45-56）；`create_archprofile_obj` 注释改为 `"""由 meta.model_profile_cls 构造 ArchProfile（spec 权威入口）。"""`
  - generic.py 头部替换为显式 import：

```python
from __future__ import annotations

from ...comm.quant import DTYPE_BYTES
from ..layers import (
    LayerSpec, NormLayer, ParallelLmLayer, ParallelSpec, VocabEmbeddingLayer,
    WeightSpec, _stream,
)
from ..layers.base_layer import _layer_registry
from ..metadata import ModelMeta
from ..modelspec import ModelSpec
from .base import ArchProfile
```

（`_stream` 已从 layers 包导出。）
- [ ] **Step 4: 运行** — Run: `python -m pytest tests/test_metadata.py tests/test_profiles_generic.py tests/test_profiles_r1.py -v`；Expected: 全 PASS（attention num_layers 需在 AttentionOp.attrs 中可配——`create_operator(..., attrs={"num_layers": 32})` 即可，无 src 改动）
- [ ] **Step 5: Commit** — `git add -A && git commit -m "refactor: drop dead estimates/profile flops passthroughs; explicit imports; tests on spec stats"`

---

### Task 8: CLI 修复 + trace 删除

**Files:**
- Modify: `src/llmsim/cli/main.py`（删 `--trace`/`--calib-yaml`/注释异常块；恢复 `infershape` 子命令）
- Delete: `src/llmsim/graph/trace.py`、`tests/test_trace.py`
- Test: `tests/test_cli.py`（重写）

**Interfaces:**
- Produces: CLI 子命令 `analyze|infershape|list-backends|gen-deploy`；`infershape` 写 `graph.json`（不跑分析）

- [ ] **Step 1: 重写测试**

```python
# tests/test_cli.py
import json

from llmsim.cli.main import main
from llmsim.util.io import dump_yaml

CFG = {
    "model": "__PLACEHOLDER__",
    "backend": "h200",
    "cpu": {"us_per_token_cpu": 1.0},
    "framework": {"name": "vllm",
                  "chunked_prefill": {"enabled": True, "chunk_size_tokens": 256},
                  "tp_size": 1},
    "infer": {"input_tokens": 32, "output_tokens": 16},
}


def make_cfg(tmp_path, model_dir):
    c = dict(CFG); c["model"] = str(model_dir)
    p = tmp_path / "cfg.yaml"
    dump_yaml(c, p)
    return p


def _write_local_model(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
           "num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 4,
           "intermediate_size": 256, "vocab_size": 1000, "max_position_embeddings": 512,
           "torch_dtype": "bfloat16"}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def test_analyze_writes_outputs(tmp_path):
    cfg = make_cfg(tmp_path, _write_local_model(tmp_path))
    out = tmp_path / "out"; out.mkdir()
    assert main(["analyze", "-c", str(cfg), "-o", str(out)]) == 0
    assert (out / "report.txt").exists() and (out / "graph.json").exists()
    assert (out / "graph.dot").exists() and (out / "model.json").exists()
    assert json.loads((out / "graph.json").read_text())["tp_size"] == 1


def test_infershape_writes(tmp_path):
    cfg = make_cfg(tmp_path, _write_local_model(tmp_path))
    out = tmp_path / "o2"; out.mkdir()
    assert main(["infershape", "-c", str(cfg), "-o", str(out), "--expand"]) == 0
    assert (out / "graph.json").exists()


def test_analyze_has_no_trace_flag(tmp_path):
    cfg = make_cfg(tmp_path, _write_local_model(tmp_path))
    import pytest
    with pytest.raises(SystemExit):
        main(["analyze", "-c", str(cfg), "--trace"])


def test_list_backends():
    assert main(["list-backends"]) == 0


def test_gen_deploy_shell(tmp_path):
    cfg = make_cfg(tmp_path, _write_local_model(tmp_path))
    assert main(["gen-deploy", "-c", str(cfg), "--shell", "-o", str(tmp_path)]) == 0
    assert (tmp_path / "deploy.sh").exists()
```

- [ ] **Step 2: 运行确认失败** — Run: `python -m pytest tests/test_cli.py -v`；Expected: FAIL（无 infershape 子命令）
- [ ] **Step 3: 实现 cli/main.py**

```python
def _cmd_infershape(args) -> int:
    sim_engine = SIMEngine(config=args.config, gpu_yaml=args.gpu_yaml,
                           cpu_yaml=args.cpu_yaml, expand=args.expand,
                           outdir=args.outdir)
    return sim_engine.write_graph()
```

`_build_parser` 中：删除 `a.add_argument("--trace", ...)`、`a.add_argument("--calib-yaml", ...)`；新增：

```python
    i = sub.add_parser("infershape", help="build graph and dump graph.json only")
    i.add_argument("-c", "--config", required=True)
    i.add_argument("-o", "--outdir", default=".")
    i.add_argument("--expand", action="store_true")
    i.add_argument("--gpu-yaml")
    i.add_argument("--cpu-yaml")
    i.set_defaults(func=_cmd_infershape)
```

`main()` 删除 L82-89 注释块（保留 `sys` import 给 `__main__`）。engine.py 增加：

```python
    def write_graph(self) -> int:
        dump_json(self.sim_worker.archprofile_obj.graph, Path(self.outdir),
                  self.sim_worker.issues)
        dump_dot(self.sim_worker.archprofile_obj.graph, Path(self.outdir))
        return 0
```

删除 `src/llmsim/graph/trace.py` 与 `tests/test_trace.py`。
- [ ] **Step 4: 运行** — Run: `python -m pytest tests/test_cli.py -q`；Expected: 全 PASS
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: restore infershape subcommand; drop dead --trace/--calib-yaml and graph/trace.py"`

---

### Task 9: DeepSeek builders（mla_moe / mla_dense / v4）+ profile 瘦身

旧公式（必须逐项对齐，来源 git 8f58549）：
- V3：`mla = 矩阵和 + 2h + ql + kl`（×L）；`dense_ffn = 3*h*intermediate`（×n_dense）；`routed_experts = (ex+shared)*3*h*mi`（×n_sparse，active `(topk+shared)*3*h*mi`×n_sparse）；`router = h*ex`（×n_sparse）；`mtp_each = mla + routed_total + router + 2h² + 2h`（active=0）；`embed/lm_head = vocab*h`
- V32：V3 + `indexer = each*L`，`each = ql*ni*ci + h*ni + 2h*ci + 5ci`
- V4：`attention = _attention_params*L`（`h*ql + ql*nl*hd + h*hd + (nl*hd//og)*(og*ol) + (og*ol)*h + ql + hd + nl`）；`mhc = mhc_each*2L + m²h`，`mhc_each = (2+m)*m*(m*h) + (2+m)*m + 3`；`compressor_csa/hca = Σ per-layer _compressor_params`；`routed_experts = (ex+shared)*3*h*mi`（×L，无 router 组件）；`mtp_each = _attention_params + routed_total + 2h`

**Files:**
- Create: `src/llmsim/model/layers/deepseek_layers.py`
- Modify: `src/llmsim/model/models/deepseek.py`（瘦身为组装层）
- Modify: `src/llmsim/model/layers/__init__.py`（导出 `_WeightsOnlyLayer`）
- Test: `tests/test_deepseek_layers.py`（新建）

**Interfaces:**
- Produces: `_layer_registry.builder("mla_moe"|"mla_dense"|"v4_moe")(meta, tp_size, li, expand) -> DecodeLayerSpec`；`DeepSeekProfile.generic_model_spec(meta, tp_size, expand)`；`build_deepseek_spec(meta, tp_size, expand) -> ModelSpec`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_deepseek_layers.py
import pytest

from helpers import build_graph, make_profile, spec_stats
from llmsim.graph.infershape import infer_shapes
from llmsim.model.metadata import extract_model_meta
from llmsim.model.registry import _layer_registry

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
V32 = dict(V3, model_type="deepseek_v32", index_topk=2048, index_n_heads=64,
           index_head_dim=128)


def test_builders_registered():
    for t in ("mla_moe", "mla_dense", "v4_moe"):
        assert _layer_registry.builder(t) is not None


def test_v3_folded_spec_structure():
    g = build_graph(extract_model_meta(V3), tp_size=2)
    dls = g.spec.decode_layers
    assert [(d.layer_type, d.num_layers) for d in dls] == \
        [("mla_dense", 3), ("mla_moe", 58), ("mtp", 1)]
    types = {o.op_type for o in g.operators}
    assert {"mla_q_a", "mla_q_b", "mla_kv_a", "mla_kv_b", "attn_mla",
            "moe_router", "moe_gateup", "moe_down"}.issubset(types)
    assert "qkv_proj" not in types
    issues = infer_shapes(g, batch=2, seq=16)
    assert [i for i in issues if i.level == "error"] == []


def test_v3_expanded_counts_layers():
    g = build_graph(extract_model_meta(V3), tp_size=1, expand=True)
    assert sum(1 for o in g.operators if o.op_type == "mla_q_a") == 61


def test_v3_weight_components_match_old_formula():
    ws = spec_stats(extract_model_meta(V3))
    by = {c.name: c for c in ws.components}
    assert {"embed", "mla", "dense_ffn", "routed_experts", "router", "mtp",
            "lm_head"} <= set(by)
    m = extract_model_meta(V3)
    h, ql, kl, qn, qr, vd = (m.hidden_size, m.q_lora_rank, m.kv_lora_rank,
                             m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim)
    nh = m.num_attention_heads
    mla_each = (h * ql + ql * nh * (qn + qr) + h * (kl + qr) + kl * nh * (qn + vd)
                + h * nh * vd + 2 * h + ql + kl)
    assert by["mla"].params == mla_each * 61
    assert by["dense_ffn"].params == 3 * h * m.intermediate_size * 3
    per_expert = 3 * h * m.moe_intermediate_size
    sparse = 58
    assert by["routed_experts"].params == (m.n_routed_experts + 1) * per_expert * sparse
    assert by["routed_experts"].active_params == \
        (m.num_experts_per_tok + 1) * per_expert * sparse
    assert by["router"].params == h * m.n_routed_experts * sparse
    assert by["mtp"].params == (mla_each + (m.n_routed_experts + 1) * per_expert
                                + h * m.n_routed_experts + h * 2 * h + 2 * h) * 1


def test_v3_official_totals():
    ws = spec_stats(extract_model_meta(V3))
    assert ws.total_params == pytest.approx(682.6e9, rel=0.001)
    assert ws.main_params == pytest.approx(671.0e9, rel=0.001)
    assert ws.active_excl_embed == pytest.approx(36.6e9, rel=0.01)
    assert ws.active_incl_embed == pytest.approx(37.6e9, rel=0.01)


def test_v32_indexer_component():
    ws = spec_stats(extract_model_meta(V32))
    by = {c.name: c for c in ws.components}
    idx = by["indexer"]
    m = extract_model_meta(V32)
    each = (m.q_lora_rank * m.index_n_heads * m.index_head_dim
            + m.hidden_size * m.index_n_heads
            + 2 * m.hidden_size * m.index_head_dim + 5 * m.index_head_dim)
    assert idx.params == each * 61
    assert idx.params > 0
```

- [ ] **Step 2: 运行确认失败** — Run: `python -m pytest tests/test_deepseek_layers.py -v`；Expected: FAIL
- [ ] **Step 3: 实现 `deepseek_layers.py`**（核心新文件；要点如下，完整实现以测试为准）

```python
"""DeepSeek MLA/MoE 与 V4 稀疏注意力的 layer builders（注册到 _layer_registry）。

权重承载规范（R18，公式与旧 profile.count 逐项对齐）：
- mla: 5 个矩阵 + 4 个 norm（norm_pre h / q_norm ql / kv_norm kl / out_norm h）
- routed_experts: MoELayer w13/w2（active=topk 份额）+ shared（active=full）
- router: LinearLayer [h, ex]（仅 V3/V32；V4 router 无权重）
- dense_ffn: 前缀 dense 层 gateup/down
- mtp: _WeightsOnlyLayer 单 WeightSpec(params=mtp_each, active=0)
- v32 indexer / v4 attention/mhc/compressor: _WeightsOnlyLayer 公式 WeightSpec
"""
from collections import Counter

from ...comm.quant import DTYPE_BYTES
from ..metadata import dtype_explicit, resolve_component_dtype
from ..registry import register_layer
from .base_layer import (
    AttentionLayer, DecodeLayerSpec, LinearLayer, MixtureOfExpertsLayer, NormLayer,
    ParallelLmLayer, ParallelSpec, VocabEmbeddingLayer, WeightSpec,
    _KernelLayer, _WeightsOnlyLayer, _stream,
)
```

实现要点：
1. `_w(meta, name, dims, kind)`：同旧（`resolve_component_dtype(meta, kind, _wdt(meta, kind))`）；`_wformula(meta, name, params, kind)`：`WeightSpec(name, [params], dtype=resolve(...), kind=kind)`
2. `@register_layer("mla_moe")` `_mla_moe_decode_layer(meta, tp_size, li, expand)`：以旧 `_mla_moe_decode_layer`（git 8f58549 L147-224）为蓝本——
   - `NormLayer(f"norm_pre{suffix}", ..., wkind="mla")`
   - 5 个 `LinearLayer` 权重 `kind="mla"`
   - `AttentionLayer(impl="mla", ...)`，且当 `meta.index_topk` 存在（V32）时传入 `index_topk=meta.index_topk`（经 `**extra` 进 attrs，Task 10 的 infer-in-class 消费）
   - `_KernelLayer attn_residual / moe_residual`（保留）
   - `LinearLayer(f"moe_router{suffix}", [x_post], [routing], op_type="moe_router", weight=_w(meta, f"router{suffix}", [meta.n_routed_experts or meta.num_experts or 0, h], "router"))`
   - `MixtureOfExpertsLayer(..., hidden_size=h, shared_experts=meta.num_shared_experts or 0, weight=_w(meta, f"w_moe{suffix}", [1], "routed_experts"))`（seed weight 仅用于 dtype）
   - `_WeightsOnlyLayer(f"mla_norms{suffix}", weight=[_w(meta, f"q_norm{suffix}", [ql], "mla"), _w(meta, f"kv_norm{suffix}", [kl], "mla"), _w(meta, f"out_norm{suffix}", [h], "mla")])`
   - **当 `meta.arch_family == "deepseek_v32"`**：再挂 `_WeightsOnlyLayer(f"indexer{suffix}", weight=[_w(meta, f"idx_q{suffix}", [ni*ci, ql], "indexer"), _w(meta, f"idx_k{suffix}", [ni, h], "indexer"), _w(meta, f"idx_s{suffix}", [2*h*ci + 5*ci], "indexer")])`
   - `DecodeLayerSpec(layer_type="mla_moe")`
3. `@register_layer("mla_dense")` `_mla_dense_decode_layer(...)`：同 `_mla_moe_decode_layer` 的 MLA 部 + `LinearLayer gateup [2*intermediate, h]`（kind="dense_ffn"）+ `silu_mul` + `LinearLayer down [h, intermediate]`（kind="dense_ffn"）+ `_WeightsOnlyLayer mla_norms`；`DecodeLayerSpec(layer_type="mla_dense")`
4. `@register_layer("v4_moe")` `_v4_decode_layer_factory`（闭包携带 lt/mlp_type）或 `_register_v4(meta, tp_size, li, expand, lt, mlp_type)`：以旧 `_v4_decode_layer` 为蓝本——
   - 真实层照旧（qkv_proj/attn sliding 或 compressor/indexer/sparse kernel 组）
   - `AttentionLayer(impl="sliding")` attrs 加 `window=meta.sliding_window`；`sparse_attn` kernel 的 `_KernelLayer` attrs 已带 ratio/topk → 换成 `AttentionLayer(impl="sparse_attn", ...)`? 不——sparse_attn 保持 `_KernelLayer`（IoOp 形状），FLOPs 走 Task 10 的 AttentionOp attrs：把 sparse_attn 构造为 `AttentionLayer(name, inputs, ["ctx"], impl="sparse_attn", num_heads=nh, num_kv_heads=nkv, head_dim=hd, window=None, ratio=r, index_topk=meta.index_topk, parallel=...)`（AttentionLayer 的 kernel map 已含 "sparse_attn"）
   - 权重：sliding `qkv_proj/o_proj` 权重 `buffer=True`（张量保留供 infershape/traffic）+ `_WeightsOnlyLayer(f"attn_params{suffix}", weight=[_wformula(meta, f"attn{suffix}", _attention_params(meta), "attention")])`
   - `_WeightsOnlyLayer(f"mhc{suffix}", weight=[_wformula(meta, f"mhc_e{suffix}", mhc_each, "mhc"), _wformula(meta, f"mhc_c{suffix}", mhc_each, "mhc")])`（hc_expand/hc_collapse 各一）；`li==0` 再挂 `_wformula(meta, "mhc_gate", m*m*h, "mhc")`
   - 压缩层：`_WeightsOnlyLayer(f"comp{suffix}", weight=[_wformula(meta, f"comp{suffix}", _compressor_params(meta, lt), lt)])`（kind=compressor_csa/compressor_hca）
   - `LinearLayer moe_router`（kind="router"）仅当 `mlp_type=="moe"`；`hash_moe` 用 `_KernelLayer`（无权重）
   - `MixtureOfExpertsLayer(..., hidden_size=h, shared_experts=..., weight_kind="routed_experts")`
   - `DecodeLayerSpec(layer_type=lt)`
5. `deepseek.py` 瘦身：删除全部死代码（注释 build_graph、`_build_v3_body`、`_mla_moe_decode_layer`、`_build_v4_body`、`_v4_decode_layer`、`mla_params`、`moe_params`、`count`、`active`、坏缩进的 `generic_model_spec`）；保留 `extract/for_type/kv_bytes_per_token(+V32/V4)/_schedules/_effective_context/_compressor_params/_wdt/_w/_int`；新 `generic_model_spec`：

```python
    def generic_model_spec(self, meta: ModelMeta, tp_size: int, expand: bool) -> ModelSpec:
        from ..layers.deepseek_layers import build_deepseek_spec
        return build_deepseek_spec(meta, tp_size, expand, profile=self)
```

`deepseek_layers.build_deepseek_spec(meta, tp_size, expand, profile)`：
- `ms.add_embed(VocabEmbeddingLayer("embed", ..., weight=_w(meta, "embed.weight", [vocab, h], "embed")))`
- V4：按 `_schedules` 折叠计数 `Counter(layer_types)` → 每个不同 lt 一个 `DecodeLayerSpec(num_layers=count)`（expand 时逐层）；V3/V32：`mla_dense × n_dense` + `mla_moe × n_sparse` 两个折叠 spec（expand 时逐层）
- MTP：`n_mtp>0` 时追加 `DecodeLayerSpec(name="mtp", layer_type="mtp", num_layers=n_mtp)` 内含 `_WeightsOnlyLayer("mtp_params", weight=[_wformula(meta, "mtp", mtp_each, "mtp")])`（`mtp.active_params` 置 0；V3 公式 `mla + routed_total + router + 2h² + 2h`；V4 公式 `_attention_params + routed_total + 2h`）
- lm_head：`NormLayer("norm_final", ..., wkind="norm_final")` + `ParallelLmLayer(..., weight=_w(meta, "lm_head.weight", [vocab, h], "lm_head"), ...)` + `LayerSpec("softmax", ["logits"], ["probs"], kernel="softmax")`
- `ModelSpec(id=..., architecture=..., config_path=meta.config_path or "")`

- [ ] **Step 4: 运行** — Run: `python -m pytest tests/test_deepseek_layers.py -v`；Expected: 全 PASS（官方总量护栏必须绿）
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: deepseek mla_moe/mla_dense/v4 builders carry all weights (R18 exact parity)"`

---

### Task 10: AttentionOp infer-in-class（V32 topk / V4 压缩）+ deepseek v4 测试

**Files:**
- Modify: `src/llmsim/model/operators/matrix_operator.py`（AttentionOp.infer_flops 有效上下文）
- Test: `tests/test_deepseek_v4.py`（重写）、`tests/test_deepseek_v3.py`（重写）

**Interfaces:**
- Produces: `AttentionOp` 支持 attrs `window`/`ratio`/`index_topk`（decode: kv=min(kv_len,window)→//ratio→min(topk)；prefill: 对 s 同规则）；`_ops_dtype_for("sparse_attn")→"attention"` 已有

- [ ] **Step 1: 重写 tests/test_deepseek_v4.py**

```python
# tests/test_deepseek_v4.py
import pytest

from helpers import make_profile, spec_stats
from llmsim.graph.infershape import compute_flops_graph, infer_shapes
from llmsim.model.metadata import extract_model_meta
from llmsim.model.operators import create_operator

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


def test_v32_kv_and_indexer():
    m = extract_model_meta(V32)
    prof = make_profile(m)
    assert prof.kv_bytes_per_token(m, "fp8", 1, 1) == pytest.approx((512 + 64 + 128) * 61 * 1.0)
    assert prof.kv_bytes_per_token(m, "fp8", 1, 2) == pytest.approx((512 + 64 + 128) * 61 * 0.5)
    ws = spec_stats(m)
    assert ws.main_params == sum(c.params for c in ws.components if c.name != "mtp")


def test_v32_attention_topk_in_operator():
    op = create_operator("attn_mla", "attention", ["q"], ["c"],
                         attrs={"op_type": "attn_mla", "num_heads": 128,
                                "head_dim": 192, "index_topk": 2048})
    tokens = 8192
    assert op.infer_flops([[1, tokens, 1]], ctx={"kv_len": tokens}) == \
        pytest.approx(4 * 1 * 2048 * 128 * 192)


def _eff(meta, lt, tokens):
    if lt == "sliding_attention":
        return min(tokens, meta.sliding_window or tokens)
    if lt == "compressed_sparse_attention":
        return min(tokens // meta.compress_rates["compressed_sparse_attention"],
                   meta.index_topk or tokens)
    return tokens // meta.compress_rates["heavily_compressed_attention"]


def test_v4_attention_flops_via_graph():
    m = extract_model_meta(V4)
    prof = make_profile(m)
    g = prof.graph
    tokens = 8192
    fl = compute_flops_graph(g, tokens=tokens, kv_len=tokens, tp=1, ep=1)
    from collections import Counter
    counts = Counter(m.layer_types)
    attn_sum = 0.0
    for lt, n in counts.items():
        kv_eff = _eff(m, lt, tokens)
        if kv_eff <= 0:
            continue
        attn_sum += n * 4 * 1 * tokens * kv_eff * m.num_attention_heads * m.head_dim
    from llmsim.graph.infershape import graph_flops_by_kind
    assert graph_flops_by_kind(g, tokens=tokens, kv_len=tokens, tp=1, ep=1)["attention"] \
        == pytest.approx(attn_sum, rel=1e-6)


def test_v4_profile_and_totals():
    m = extract_model_meta(V4)
    assert m.arch_family == "deepseek_v4" and m.expert_dtype == "fp4"
    ws = spec_stats(m)
    assert ws.total_params == pytest.approx(1.6e12, rel=0.05)
    assert ws.active_excl_embed == pytest.approx(49e9, rel=0.03)
    names = {c.name for c in ws.components}
    assert {"attention", "mhc", "compressor_csa", "compressor_hca",
            "routed_experts", "mtp", "embed", "lm_head"} <= names
    routed = next(c for c in ws.components if c.name == "routed_experts")
    assert routed.dtype == "fp4"
    mtp = next(c for c in ws.components if c.name == "mtp")
    assert mtp.scale_bytes > 0


def test_v4_default_layer_schedule_and_infershape():
    m = extract_model_meta(V4)
    assert m.layer_types[0] == "sliding_attention"
    assert m.layer_types[1] == "sliding_attention"
    assert "compressed_sparse_attention" in m.layer_types
    assert "heavily_compressed_attention" in m.layer_types
    assert m.mlp_layer_types[:3] == ["hash_moe"] * 3
    g = make_profile(m, tp_size=2).graph
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    types = {o.op_type for o in g.operators}
    assert {"compressor_csa", "compressor_hca", "indexer_topk", "sparse_attn",
            "hc_expand", "hc_collapse", "hash_moe_router"}.issubset(types)
```

tests/test_deepseek_v3.py 补两个旧断言（文件在 Task 9 已由 test_deepseek_layers 覆盖大部分；本任务新增 kv/bytes 用例）：

```python
# tests/test_deepseek_v3.py（在 Task 9 的 test_deepseek_layers.py 之外新建，聚焦 kv/bytes）
import pytest

from helpers import make_profile, spec_stats
from llmsim.model.metadata import extract_model_meta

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


def test_v3_kv_cache_uses_latent():
    m = extract_model_meta(V3)
    prof = make_profile(m)
    assert prof.kv_bytes_per_token(m, "fp8", tp=1, pp=1) == pytest.approx((512 + 64) * 61 * 1.0)


def test_v3_fp8_total_below_bf16_equivalent():
    ws = spec_stats(extract_model_meta(V3))
    all_bf16 = sum(c.params * 2.0 + c.scale_bytes for c in ws.components)
    assert ws.total_bytes < all_bf16


def test_v3_mtp_excluded_from_main():
    ws = spec_stats(extract_model_meta(V3))
    assert ws.main_params == sum(c.params for c in ws.components if c.name != "mtp")
    assert ws.total_params > ws.main_params
```

- [ ] **Step 2: 运行确认失败** — Run: `python -m pytest tests/test_deepseek_v3.py tests/test_deepseek_v4.py -v`；Expected: FAIL（AttentionOp 无 window/ratio/index_topk）
- [ ] **Step 3: 实现 AttentionOp**

```python
class AttentionOp(OperatorSpec):
    """fused attention：in[0]=[b, s, ...]，out=[b, s, n_pc*hd]；
    flops=4·n_pc·d_h·(q·kv_eff)。kv_eff 由 attrs 裁剪（infer-in-class）：
    window（V4 sliding）→ ratio（V4 压缩）→ index_topk（V32/V4 csa）。"""
    kernel: str = "attention"

    def infer_shapes(self, in_shapes):
        b, s = self._b_s(in_shapes)
        hd = int(self.attrs.get("head_dim") or 0)
        n_pc = int(self.attrs.get("num_heads_per_card") or 1)
        return [[b, s, n_pc * hd]]

    def _kv_eff(self, kv: int) -> int:
        window = self.attrs.get("window")
        if window:
            kv = min(kv, int(window))
        ratio = self.attrs.get("ratio")
        if ratio:
            kv = kv // int(ratio)
        topk = self.attrs.get("index_topk")
        if topk:
            kv = min(kv, int(topk))
        return kv

    def infer_flops(self, in_shapes, ctx=None):
        b, s = self._b_s(in_shapes)
        d = int(self.attrs.get("head_dim") or 0)
        n_pc = int(self.attrs.get("num_heads") or self.attrs.get("num_heads_per_card") or 0)
        if ctx and ctx.get("kv_len"):
            q, kv = 1, int(ctx["kv_len"])
        else:
            q = kv = s
        kv = self._kv_eff(kv)
        return 4.0 * b * q * kv * n_pc * d
```

（注意：Task 10 与 Task 5 都改 matrix_operator.py，按任务顺序执行即可；最终 MatmulOperator 含 topk flops + weight memory，AttentionOp 含 _kv_eff。）
- [ ] **Step 4: 运行** — Run: `python -m pytest tests/test_deepseek_v3.py tests/test_deepseek_v4.py tests/test_deepseek_layers.py tests/test_profiles_generic.py -v`；Expected: 全 PASS
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: attention effective-context infer-in-class (v32 topk, v4 window/ratio); deepseek parity tests"`

---

### Task 11: 其余测试迁移（import 路径 + 语义）

**Files:**
- Modify: `tests/test_builder.py`、`tests/test_ir.py`、`tests/test_ir_assembly.py`、`tests/test_layers_spec.py`、`tests/test_infershape.py`、`tests/test_infershape_moe_all.py`、`tests/test_dump.py`、`tests/test_registry.py`、`tests/test_mixed_dtype_weights.py`、`tests/test_quant.py`、`tests/test_sim_config.py`、`tests/test_deploy.py`

- [ ] **Step 1: 纯 import 修正（sed 级）**

| 文件 | 替换 |
| --- | --- |
| test_quant.py | `from llmsim.model.quant import` → `from llmsim.comm.quant import` |
| test_sim_config.py | `from llmsim.sim.config import` → `from llmsim.config.config import` |
| test_deploy.py | `from llmsim.sim.config import` → `from llmsim.config.config import` |
| test_builder/test_ir_assembly/test_infershape/test_infershape_moe_all/test_dump/test_registry/test_mixed_dtype_weights | `from llmsim.graph.builder import build_graph` → `from helpers import build_graph`；`from llmsim.graph.layers import ...` → `from llmsim.model.layers import ...`；`from llmsim.graph.registry import ...` → `from llmsim.model.registry import ...`；`from llmsim.graph.operators import ...` → `from llmsim.model.operators import ...`；`from llmsim.model.profiles import ...` → `from llmsim.model.models import ...`；`profile_for(m)` → `make_profile(m)`（test_mixed 加 `from helpers import make_profile`） |

- [ ] **Step 2: 语义修正（逐文件）**
  - **test_builder.py**：`moe_meta()` 增 `hidden_size 无需改`；断言更新——`"gate_up_proj"` → `"gateup_proj"`；流名 `"up_gate"` → `"gateup_out"`；删除对 `layer0_resid_mlp` 的断言（新 dense builder 无 residual_add，残差经 norm_post 双输出）——`test_residual_stream_tensors_distinct` 改为断言 `{x_embed, y_attn_residual, y_mlp}` 三流存在；`test_moe_graph` 断言 `"moe_router" in types and "moe_gateup" in types and "moe_down" in types`、`layer_type == "moe"` 保留
  - **test_ir.py**：`from llmsim.graph import Operator, OperatorSpec, ModelSpec` → `from llmsim.graph import Graph, TensorSpec` + `from llmsim.model.operators import OperatorSpec` + `from llmsim.model.modelspec import ModelSpec`；删除 `assert Operator is OperatorSpec` 行；`test_operator_spec_rename_and_alias` 改名 `test_operator_spec_rename`，只断言 create_operator 行为
  - **test_ir_assembly.py**：`g.spec.weight_stats(meta)` → `g.spec.weight_stats`（属性）；`test_spec_module_removed` 保留（`llmsim.graph.spec` 仍不存在）；`test_deepseek_spec_mla_and_moe_layers` 中 `decode_layers[0]` → `decode_layers[1]`（mla_dense 在前）；V4 folded 层数断言 `len(g.spec.decode_layers) == 3` → `== len(set(meta.layer_types)) + 1`（含 mtp）——V4 meta num_nextn=0 时即 `len(set(layer_types))`；`test_flat_bridge_removed` 删除（builder 模块已不存在）
  - **test_layers_spec.py**：RopeLayer 参数化行 `("activation", ["rotary"])` → `("rope", ["rope"])`；MoE 参数化行与 `test_moe_layer_fused/hidden_out` 改为 Task 4 新契约（3 ops：`moe_gateup/silu_mul/moe_down`；`hidden_out == 2*intermediate` 于 gateup）；`test_vocab_embedding_layer` 删 `attrs["vocab"]` 断言；`ops_dtype` 断言中 `VocabEmbeddingLayer → "io"` 保留
  - **test_infershape.py**：`g.tensor("up_gate")` → `g.tensor("gateup_out")`（2 处）；`test_registry_has_no_legacy_infer_functions` 改为按 ops_dtype 键集断言：

```python
def test_registry_keyed_by_ops_dtype():
    from llmsim.model.operators.base_operator import _op_registry
    assert {"matmul", "bmm", "attention", "moe", "norm", "activation",
            "io", "rope"} <= set(_op_registry.all())
```

deepseek 用例不变（builder 换 helpers）
  - **test_infershape_moe_all.py**：import 换 helpers；`test_v32_profile_selected` 改用 `make_profile(m)` 断言 `type(prof).__name__ == "V32Profile"`（删除 `profile_of` import）
  - **test_dump.py**：import 换 helpers；`'"layer0_resid_mlp" -> "y_mlp"'` → `'"layer0_down" -> "y_mlp"'`（3 处，含 expanded `layer1_resid_mlp`→`layer1_down`）；`"y_mlp_final"` 断言链相应保持（fold 逻辑用 `detail[-1]`——新 dense 最后层是 `layer0_down`，输出 `y_mlp` ✓）；`test_dot_collapsed_other_layers` 其余断言保留
  - **test_registry.py**：全文替换为新 API（OpMeta/register_op 已不存在）：

```python
# tests/test_registry.py
from llmsim.model.registry import (
    LayerRegistry, LayerEntry, ModelRegistry, register_layer, register_model,
    _layer_registry, _model_registry,
)
from llmsim.model.operators.base_operator import OpRegistry, _op_registry
from helpers import build_graph
from llmsim.model.metadata import ModelMeta, extract_model_meta


def _meta():
    return ModelMeta(architecture="XForCausalLM", model_type="x",
                     num_hidden_layers=1, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=4, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)


def _mt_config(model_type: str) -> dict:
    base = {
        "num_hidden_layers": 2, "hidden_size": 256, "num_attention_heads": 8,
        "num_key_value_heads": 8, "vocab_size": 4096, "intermediate_size": 512,
        "moe_intermediate_size": 64, "n_routed_experts": 8, "num_experts_per_tok": 2,
        "q_lora_rank": 32, "kv_lora_rank": 16, "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4, "v_head_dim": 8,
    }
    return dict(base, model_type=model_type)


def test_op_registry_keyed_by_ops_dtype():
    assert {"matmul", "bmm", "attention", "moe", "norm", "activation", "io",
            "rope"} <= set(_op_registry.all())


def test_op_registry_round_trip():
    r = OpRegistry()
    r.register(_op_registry.get("matmul"))          # 类对象注册
    assert r.get("matmul") is _op_registry.get("matmul")
    r.deregister("matmul")
    assert r.get("matmul") is None


def test_layer_register_and_builder():
    assert _layer_registry.builder("dense") is not None
    assert _layer_registry.builder("moe") is not None

    def fake_builder(a, b):
        return a + b

    register_layer("my_layer", fake_builder)
    assert _layer_registry.builder("my_layer")(1, 2) == 3
    assert _layer_registry.builder("no_such_layer") is None
    assert "my_layer" in _layer_registry.all()


def test_model_registry_dispatch():
    class FakeProfile:
        family = "fake"

    r = ModelRegistry()
    r.register(r"fakemodel.*", FakeProfile)
    assert isinstance(r.profile_for("fakemodel_1"), FakeProfile)
    assert r.profile_for("other") is None
    r.deregister_all()
    assert r.profile_for("fakemodel_1") is None


def test_default_model_registry_has_entries():
    assert len(_model_registry._models) >= 1
    assert _model_registry.profile_for("llama") is not None


def test_unknown_op_type_falls_back_to_io_graceful():
    from llmsim.model.layers.base_layer import _KernelLayer
    g = build_graph(_meta())
    g.spec.lm_head.append(_KernelLayer("mystery", "no_such_op", ["x_embed"], ["zzz"]))
    issues = __import__("llmsim.graph.infershape", fromlist=["infer_shapes"]).infer_shapes(g)
    errors = [i for i in issues if i.level == "error"]
    assert not any("no registry entry" in i.message for i in errors)
    assert len(g.tensors["zzz"].shape) == 3


def test_arity_mismatch_is_error():
    from llmsim.model.layers.base_layer import _KernelLayer
    from llmsim.graph.infershape import infer_shapes
    g = build_graph(_meta())
    g.spec.lm_head.append(_KernelLayer("bad_resid", "residual_add", ["x_embed"], ["zzz"]))
    errors = [i for i in infer_shapes(g) if i.level == "error"]
    assert any("expected 2 inputs" in i.message for i in errors)


def test_model_type_only_routing_no_architectures():
    from llmsim.model.models import get_profile
    cases = {"deepseek_v3": "deepseek_v3", "deepseek_r1_flash": "deepseek_v3",
             "deepseek_v32": "deepseek_v32", "deepseek_v4": "deepseek_v4",
             "llama": "generic"}
    for model_type, family in cases.items():
        assert get_profile(_mt_config(model_type)).family == family


def test_model_type_only_deepseek_v3_builds_mla_ops():
    m = extract_model_meta(_mt_config("deepseek_v3"))
    types = {o.op_type for o in build_graph(m).operators}
    assert "mla_q_a" in types and "qkv_proj" not in types
```

  - **test_mixed_dtype_weights.py**：import 换 helpers/`llmsim.model.layers`（`layer_dtype_summary, dump_spec_json` 现位于 `llmsim.model.modelspec`）；`m.weight_stats` → `ws = spec_stats(m)`；`profile_for(m).build_graph(...)` → `make_profile(m).graph`；`summary["embed.weight"]` 断言保留（weight_dtype_map 按权重名）；`by_name["mla"]` 等断言改自 `ws.components`；V3 名 `"experts_fp4"` 断言改 `routed.dtype == "fp4"`（test_v3_expert_dtype_authoritative_on_default_path 中 `c.name == "routed_experts"`）
- [ ] **Step 3: 全量回归** — Run: `python -m pytest -q`；Expected: 除已知新断言外全绿；如有失败，仅允许本次列出的文件
- [ ] **Step 4: Commit** — `git add -A && git commit -m "test: migrate remaining suite to spec/profile API; update stream-name contracts"`

---

### Task 12: 文档与目录结构

**Files:**
- Modify: `README.md`（重写结构/用法/需求映射）
- Rename: `doc/skill_vibe.md` → `docs/skill_vibe.md`（删空目录 `doc/`）

- [ ] **Step 1: 移动需求文档** — `git mv doc/skill_vibe.md docs/skill_vibe.md && rmdir doc`
- [ ] **Step 2: 重写 README**（要点：简介一段；安装 `pip install -e ".[hub]"`；CLI 四命令用法示例；目录树对齐现状——`engine.py`/`worker/`/`comm/quant.py`/`config/`（含 yaml）/`model/{layers,operators,models,registry,resolver,stats,metadata,modelspec}`/`graph/{ir,infershape,dump}`/`sim/{compute,memory}`/`backends/`/`deploy/`/`util/io.py`；需求映射表以 `docs/skill_vibe.md` 编号对齐新路径；测试 `python -m pytest`）
- [ ] **Step 3: Commit** — `git add -A && git commit -m "docs: merge doc/ into docs/, rewrite README to post-refactor structure"`

---

### Task 13: 全量验证

- [ ] **Step 1: 测试全绿** — Run: `python -m pytest -q`；Expected: 0 failed（用例数 ≥ 157）
- [ ] **Step 2: 8 个示例全通过**

```bash
for f in examples/analyze_*.yaml; do
  out=/tmp/llmsim_verify/$(basename "$f" .yaml)
  python -m llmsim.cli.main analyze -c "$f" -o "$out" || exit 1
done
```

Expected: 8 个目录均生成 report.txt/graph.json；DeepSeek 5 个示例 report 含 `routed_experts` 组件且 v3 total ≈ 682.6e9（report.json `model.weights.total_params`）
- [ ] **Step 3: wheel 打包检查**

```bash
python -m build --wheel -o /tmp/llmsim_dist && python - <<'EOF'
import zipfile, glob
w = glob.glob("/tmp/llmsim_dist/*.whl")[0]
names = zipfile.ZipFile(w).namelist()
assert any("llmsim/comm/__init__.py" in n for n in names), names[:20]
assert any("llmsim/config/__init__.py" in n for n in names)
assert any("llmsim/config/calibration.yaml" in n for n in names)
assert not any("llmsim/graph/trace.py" in n for n in names)
print("wheel OK:", w)
EOF
```

- [ ] **Step 4: 冗余扫描收尾** — `grep -rn "register_op\|Operator = OperatorSpec\|try_import_torch\|estimate_num_params\|_spec_carried_weight_stats\|graph/builder\|model.profiles\|model.quant\|sim.config" src/ tests/ --include="*.py"`；Expected: 无匹配（test 文件中的历史名仅允许出现在注释/文档字符串中，若有则清理）
- [ ] **Step 5: Commit（如有收尾）+ 汇报** — 最终汇报：用例数、示例结果、wheel 检查结果

---

## 附：关键旧公式（供 Task 9/10 实现对照，来源 git 8f58549）

```
mla_params(meta)   = h*ql + ql*nh*(qn+qr) + h*(kl+qr) + kl*nh*(qn+vd) + h*nh*vd + 2h + ql + kl
moe_params         = (ex+shared)*3*h*mi (+ router h*ex)；active = (topk+shared)*3*h*mi (+ router)
V3 mtp_each        = mla + routed_total + router + 2h² + 2h
V32 indexer_each   = ql*ni*ci + h*ni + 2h*ci + 5ci
V4 attention_each  = h*ql + ql*nl*hd + h*hd + (nl*hd//og)*(og*ol) + (og*ol)*h + ql + hd + nl
V4 mhc_each        = (2+m)*m*(m*h) + (2+m)*m + 3；mhc = mhc_each*2L + m²h
V4 compressor(lt)  = csa: 2*h*2*hd + r*2*hd + hd + indexer_part
                     hca: 2*h*hd + r*hd + hd；sliding: 0
V4 mtp_each        = attention_each + routed_total + 2h
V4 effective_ctx   = sliding: min(t, sliding_window)；csa: min(t//r, index_topk)；hca: t//r
```
