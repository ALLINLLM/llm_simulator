# 需求 12-14 实现计划：语义层 IR 重构 + 算子融合 + 注册中心 + 混合 dtype 权重

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 graph IR 重构为 Graph → ModelSpec → DecodeLayerSpec → LayerSpec(语义层原语) → OperatorSpec 装配；融合 attn/gate_up/MoE 算子；抽出 Op/Layer/Model 注册中心并校准全算子 infershape（含 MoE）；支持逐 weight 混合 dtype。

**Architecture:** `graph/layers.py` 定义语义层原语（`WeightSpec`/`ParallelSpec`/`LayerSpec` 族 + `DecodeLayerSpec`/`ModelSpec`）；`graph/ir.py` 只留 `TensorSpec`/`OperatorSpec`/`Graph`；`graph/registry.py` 承载 Op/Layer/Model 三注册表并驱动 infershape；profiles 经语义层装配 ModelSpec；权重字节从 `WeightSpec.dtype` 单一来源汇总。

**Tech Stack:** Python 3.12+，dataclasses，pytest；无第三方运行时依赖（torch 仅 trace 可选路径）。

## Global Constraints

- 现有 **157 测试全绿**为基准，任何任务不得降级（涉及到的既有测试在各自任务内同步改写，属允许范围）。
- 删除且**不提供兼容 shim**：`Graph.add_operator`、`Graph.operators` 字段、`spec_from_ops`、`flatten_spec`、`graph/spec.py`、裸 `up_proj`/`gate_proj`/`attn_score`/`attn_softmax`/`attn_v`/`attn_concat`/`attn_reshape`。
- 保留**名称别名**：`Operator = OperatorSpec`；`ModelSpec.layers` → `ModelSpec.decode_layers`（新名）。
- 语义层原语基类名 = `LayerSpec`；模型 body 层容器名 = `DecodeLayerSpec`；并行切分类名 = `ParallelSpec`；`lm_head` 专用对象 = `ParallelLmLayer`。
- 所有矩阵乘必须封装为 `LinearLayer`（承载 `WeightSpec`+`ParallelSpec`）；embedding→`VocabEmbeddingLayer`；norm→`NormLayer`；rotary→`RopeLayer`；attn→`AttentionLayer`；MoE→`MixtureOfExpertsLayer`。
- dtype 决策顺序（`layer_dtypes` 未命中时）：`fixed` 组件恒自身 > config `layer_dtypes` > `quant.method`。**控制器偏差（Task 7 确认）**：权重解析的最终回退用 `quant.method`，**不使用** OpRegistry `default_dtype`（该注册表默认仅用于 infershape 的 tensor dtype 分配）——因为"registry 默认优先"会与本文档自身 `test_default_without_layer_dtypes_unchanged`（plain fp8 → mla=fp8）冲突，既有行为优先。显式配置（layer_dtypes/expert_dtype）驱动的组件为权威 dtype（`explicit_dtype=True`），在 `bytes_with_quant`/`expert_share` 中不被运行时 quant 重算。
- 测试命令：`.venv/bin/python -m pytest <file> -v`（仓库根目录）；提交粒度：每步一个 commit，只 add 相关文件；勿动 `.gitignore`/`doc/skill_vibe.md`/`docs/`/`examples/` 未提交通用文件之外的内容。

---

### Task 1: `graph/layers.py` 语义层原语（纯新增）

**Files:**
- Create: `src/llmsim/graph/layers.py`
- Test: `tests/test_layers_spec.py`

**Interfaces:**
- Consumes: `Operator`（`graph/ir.py`，别名 `OperatorSpec` 在本任务之后由 Task 3 引入，此处用 `Operator` 即可）、`DTYPE_BYTES`（`model/quant.py`）、`ParallelConfig/HardwareConfig/SamplingConfig`（`sim/config.py`）。
- Produces: `Graph`/`ModelSpec`/`DecodeLayerSpec`/`LayerSpec`（基类 + `LinearLayer`/`VocabEmbeddingLayer`/`ParallelLmLayer`/`NormLayer`/`RopeLayer`/`AttentionLayer`/`MixtureOfExpertsLayer`）/`WeightSpec`/`ParallelSpec`。Task 4/5 装配依赖 `ModelSpec.add_embed/add_lm_head/add_decode_layer`、`DecodeLayerSpec.add`、`Operators 属性`。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_layers_spec.py
from llmsim.graph.layers import (
    WeightSpec, ParallelSpec, LinearLayer, VocabEmbeddingLayer, ParallelLmLayer,
    NormLayer, RopeLayer, AttentionLayer, MixtureOfExpertsLayer,
    DecodeLayerSpec, ModelSpec,
)

def test_weight_spec_bytes():
    w = WeightSpec(name="qkv", dims=[1536, 128], dtype="fp8")
    assert w.flat_params == 196608
    assert abs(w.bytes() - 196608.0) < 1e-9          # fp8=1B

def test_layer_parallel_defaults():
    p = ParallelSpec()
    assert p.mode == "none" and p.out_per_card is None

def test_linear_layer_op_specs_expand():
    ln = LinearLayer(name="l0_qkv", inputs=["x_pre"], outputs=["qkv"],
                     op_type="qkv_proj",
                     weight=WeightSpec(name="w_qkv", dims=[480, 128]),
                     parallel=ParallelSpec(mode="column", out_per_card=240))
    ops = ln.op_specs()
    assert len(ops) == 1
    o = ops[0]
    assert o.op_type == "qkv_proj" and o.inputs == ["x_pre"] and o.outputs == ["qkv"]
    assert o.attrs["out_dim_per_card"] == 240 and o.attrs["tp"] == "column"

def test_vocab_embedding_layer():
    v = VocabEmbeddingLayer(name="embed", inputs=["input_ids"], outputs=["x_embed"],
                            weight=WeightSpec(name="w_emb", dims=[32000, 128]))
    (o,) = v.op_specs()
    assert o.op_type == "embedding" and o.attrs["vocab"] == 32000

def test_lm_head_maps_to_parallel_lm():
    lm = ParallelLmLayer(name="lm_head", inputs=["y_n"], outputs=["logits"],
                         weight=WeightSpec(name="w_lm", dims=[32000, 128]),
                         parallel=ParallelSpec(mode="column", out_per_card=16000))
    (o,) = lm.op_specs()
    assert o.op_type == "lm_head" and o.attrs["out_dim_per_card"] == 16000
    assert o.attrs["tp"] == "column"

def test_norm_and_rope_layers():
    (n,) = NormLayer(name="norm_pre", inputs=["x"], outputs=["x_pre"],
                     hidden=128).op_specs()
    assert n.op_type == "rmsnorm" and n.attrs["hidden"] == 128
    (r,) = RopeLayer(name="rotary", inputs=["qkv"], outputs=["qkv_rot"],
                     head_dim=16).op_specs()
    assert r.op_type == "rotary" and r.attrs["head_dim"] == 16

def test_attention_sdpa_fused():
    (a,) = AttentionLayer(name="l0_attn", inputs=["qkv_rot"], outputs=["ctx"],
                          impl="sdpa", num_heads=8, num_kv_heads=4, head_dim=16,
                          parallel=ParallelSpec(mode="kv_heads", num_heads_per_card=8,
                                                num_kv_heads_per_card=4)).op_specs()
    assert a.op_type == "attn" and a.attrs["tp"] == "kv_heads"
    assert a.attrs["num_heads_per_card"] == 8

def test_moe_layer_fused():
    ops = MixtureOfExpertsLayer(
        name="l0_moe", inputs=["x_post", "routing"], outputs=["y"],
        num_experts=8, num_experts_per_tok=2, intermediate=256,
        weight=WeightSpec(name="w_experts", dims=[256 * 8, 128]),
        parallel=ParallelSpec(mode="experts", out_per_card=8),
        fused=True).op_specs()
    assert [o.op_type for o in ops] == ["moe_experts"]
    assert ops[0].attrs["tp"] == "experts"

def test_decode_layer_and_model_assembly():
    dl = DecodeLayerSpec(name="layer0", depth=0, layer_type="dense")
    dl.add(LinearLayer(name="l0_qkv", inputs=["x"], outputs=["q"],
                       op_type="qkv_proj",
                       weight=WeightSpec(name="w", dims=[240, 128]),
                       parallel=ParallelSpec(mode="column", out_per_card=240)))
    dl.add(NormLayer(name="l0_norm", inputs=["y"], outputs=["y2"], hidden=128))
    assert [o.name for o in dl.operators] == ["l0_qkv", "l0_norm"]

    ms = ModelSpec(id="t", architecture="T")
    ms.add_embed(VocabEmbeddingLayer("embed", ["in"], ["e"],
                                     weight=WeightSpec("w", [100, 8])))
    ms.add_decode_layer(dl)
    ms.add_lm_head(ParallelLmLayer("lm_head", ["y2"], ["logits"],
                                   weight=WeightSpec("w", [100, 8])))
    names = [o.name for o in ms.operators]
    assert names == ["embed", "l0_qkv", "l0_norm", "lm_head"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_layers_spec.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'llmsim.graph.layers'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/graph/layers.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..model.quant import DTYPE_BYTES
from .ir import Operator

if TYPE_CHECKING:
    from ..sim.config import HardwareConfig, ParallelConfig, SamplingConfig


@dataclass
class WeightSpec:
    name: str
    dims: list[int]
    dtype: str = "bf16"
    params: int = 0
    scale_type: str = "per_channel"

    @property
    def flat_params(self) -> int:
        if self.params:
            return self.params
        n = 1
        for d in self.dims:
            n *= int(d)
        return n

    def bytes(self) -> float:
        return self.flat_params * DTYPE_BYTES.get(self.dtype, 2.0)


@dataclass
class ParallelSpec:
    mode: str = "none"                     # column | row | kv_heads | experts | none
    axis: int = 0
    out_per_card: int | None = None
    num_heads_per_card: int | None = None
    num_kv_heads_per_card: int | None = None
    reduce: str = "allreduce"


@dataclass
class LayerSpec:
    name: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    attrs_extra: dict = field(default_factory=dict)
    kernel: str = ""                       # 展开 kernel op_type（空=多个 kernel 需覆盖 op_specs）

    def op_specs(self) -> list[Operator]:
        if not self.kernel:
            raise NotImplementedError(f"op_specs() not implemented for {type(self).__name__}")
        attrs = {"tp": self.parallel.mode, **self.attrs_extra}
        if self.parallel.out_per_card is not None:
            attrs["out_dim_per_card"] = self.parallel.out_per_card
        if self.parallel.num_heads_per_card is not None:
            attrs["num_heads_per_card"] = self.parallel.num_heads_per_card
        if self.parallel.num_kv_heads_per_card is not None:
            attrs["num_kv_heads_per_card"] = self.parallel.num_kv_heads_per_card
        return [Operator(self.name, self.kernel, list(self.inputs), list(self.outputs), attrs=attrs)]


class LinearLayer(LayerSpec):
    weight: WeightSpec = field(default=None)  # type: ignore  # 由 __init__ 设置
    bias: WeightSpec | None = field(default=None)
    activation: str = "none"                 # none | silu_and_mul | gelu

    def __init__(self, name, inputs=None, outputs=None, *, op_type="", weight=None,
                 bias=None, parallel=None, attrs_extra=None, activation="none"):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel or ParallelSpec(),
                         attrs_extra=attrs_extra or {}, kernel=op_type or name.split("_")[-1])
        self.weight = weight or WeightSpec(name=f"{name}.weight", dims=[0])
        self.bias = bias
        self.activation = activation

    def op_specs(self) -> list[Operator]:
        (o,) = super().op_specs()
        o.attrs["weight_dims"] = list(self.weight.dims)
        o.attrs["weight_dtype"] = self.weight.dtype
        if self.activation and self.activation != "none":
            o.attrs["activation"] = self.activation
        if self.bias is not None:
            o.attrs["bias_dims"] = list(self.bias.dims)
        return [o]


class VocabEmbeddingLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, weight=None, parallel=None):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel or ParallelSpec(), kernel="embedding")
        self.weight = weight or WeightSpec(name=f"{name}.weight", dims=[0, 0])

    def op_specs(self) -> list[Operator]:
        (o,) = super().op_specs()
        vocab, hidden = self.weight.dims[0], self.weight.dims[1]
        o.attrs.update({"vocab": vocab, "hidden": hidden, "weight_dtype": self.weight.dtype})
        return [o]


class ParallelLmLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, weight=None, parallel=None):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel or ParallelSpec(mode="column"), kernel="lm_head")
        self.weight = weight or WeightSpec(name=f"{name}.weight", dims=[0, 0])

    def op_specs(self) -> list[Operator]:
        (o,) = super().op_specs()
        vocab, hidden = self.weight.dims[0], self.weight.dims[1]
        if o.attrs.get("out_dim_per_card") is None:
            o.attrs["out_dim_per_card"] = vocab
        o.attrs.update({"vocab": vocab, "hidden": hidden, "weight_dtype": self.weight.dtype})
        return [o]


class NormLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, hidden=0, eps=1e-6, affine=True):
        super().__init__(name=name, inputs=inputs, outputs=outputs, kernel="rmsnorm")
        self.hidden = hidden
        self.eps = eps
        self.affine = affine

    def op_specs(self) -> list[Operator]:
        (o,) = super().op_specs()
        o.attrs.update({"hidden": self.hidden, "eps": self.eps, "affine": self.affine})
        return [o]


class RopeLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, head_dim=0, rotary_dim=None, theta=10000.0):
        super().__init__(name=name, inputs=inputs, outputs=outputs, kernel="rotary")
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.theta = theta

    def op_specs(self) -> list[Operator]:
        (o,) = super().op_specs()
        o.attrs.update({"head_dim": self.head_dim, "theta": self.theta})
        return [o]


class AttentionLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, impl="sdpa", num_heads=0, num_kv_heads=0,
                 head_dim=0, parallel=None, mla_attrs=None, **extra):
        kernel = {"sdpa": "attn", "sliding": "attn", "mla": "attn_mla",
                  "sparse_attn": "sparse_attn"}.get(impl, "attn")
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel or ParallelSpec(), kernel=kernel,
                         attrs_extra={"head_dim": head_dim, **extra})
        self.impl = impl
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.mla_attrs = mla_attrs or {}

    def op_specs(self) -> list[Operator]:
        (o,) = super().op_specs()
        if o.attrs.get("num_heads_per_card") is None:
            o.attrs["num_heads_per_card"] = self.num_heads
        o.attrs["num_kv_heads_per_card"] = (self.parallel.num_kv_heads_per_card
                                            or self.num_kv_heads)
        if self.impl == "mla":
            o.attrs.update(self.mla_attrs)
        return [o]


class MixtureOfExpertsLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, num_experts=0, num_experts_per_tok=1,
                 shared_experts=0, intermediate=0, weight=None, parallel=None, fused=True):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel or ParallelSpec(mode="experts"),
                         kernel="moe_experts", attrs_extra={
                             "num_experts": num_experts,
                             "num_experts_per_tok": num_experts_per_tok,
                             "num_shared_experts": shared_experts,
                             "intermediate": intermediate,
                             "fused": fused})
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.shared_experts = shared_experts
        self.intermediate = intermediate
        self.weight = weight or WeightSpec(name=f"{name}.weight", dims=[0, 0])
        self.fused = fused

    def op_specs(self) -> list[Operator]:
        (o,) = super().op_specs()
        o.attrs["weight_dtype"] = self.weight.dtype
        if o.attrs.get("out_per_card") is None:
            o.attrs["num_experts_per_card"] = self.parallel.out_per_card or self.num_experts
        return [o]


@dataclass
class DecodeLayerSpec:
    name: str
    depth: int = 0
    layer_type: str = "dense"
    sub_layers: list = field(default_factory=list)
    num_layers: int = 1
    params: dict = field(default_factory=dict)

    def add(self, layer: LayerSpec) -> None:
        self.sub_layers.append(layer)

    @property
    def operators(self) -> list[Operator]:
        out: list[Operator] = []
        for sl in self.sub_layers:
            out.extend(sl.op_specs())
        return out


@dataclass
class ModelSpec:
    id: str = ""
    architecture: str = ""
    config_path: str = ""
    embed: list = field(default_factory=list)          # list[LayerSpec]
    decode_layers: list = field(default_factory=list)  # list[DecodeLayerSpec]
    lm_head: list = field(default_factory=list)        # list[LayerSpec]
    tensors: dict = field(default_factory=dict)
    parallel: "ParallelConfig | None" = None
    hardware: "HardwareConfig | None" = None
    sampling: "SamplingConfig | None" = None

    def add_embed(self, layers) -> None:
        if isinstance(layers, (list, tuple)):
            self.embed.extend(layers)
        else:
            self.embed.append(layers)

    def add_lm_head(self, layers) -> None:
        if isinstance(layers, (list, tuple)):
            self.lm_head.extend(layers)
        else:
            self.lm_head.append(layers)

    def add_decode_layer(self, layer: DecodeLayerSpec) -> None:
        self.decode_layers.append(layer)

    @property
    def operators(self) -> list[Operator]:
        out: list[Operator] = []
        for l in self.embed:
            out.extend(l.op_specs())
        for dl in self.decode_layers:
            out.extend(dl.operators)
        for l in self.lm_head:
            out.extend(l.op_specs())
        return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_layers_spec.py -v`
Expected: PASS（10/10）

- [ ] **Step 5: Run full suite (regression guard)**

Run: `.venv/bin/python -m pytest -q`
Expected: 157 passed（Task 1 纯新增，不破坏既有）

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/graph/layers.py tests/test_layers_spec.py
git commit -m "feat: semantic layer primitives (LayerSpec/DecodeLayerSpec/ModelSpec)"
```

---

### Task 2: 稠密/稀疏算子融合（attn + gate_up + FusedMoE）

**Files:**
- Modify: `src/llmsim/graph/builder.py`、`src/llmsim/graph/infershape.py`、`src/llmsim/model/profiles/deepseek.py`（V3 的 moe_down 移除）
- Test: `tests/test_builder.py`、`tests/test_infershape.py`（同步改写）

**Interfaces:**
- Consumes: 现 `Graph`/`Operator`（Task 3/4 再重构容器，本任务不改结构）。
- Produces: 新/改 kernel op_type：`attn`（fused SDPA，in `[qkv]` out `[ctx]`）、`gate_up_proj`（out `2*out_per_card`... 即 `out_dim_per_card=2*i/tp`）、`silu_mul`（in `[up_gate]` out `[act]`）、FusedMoE `moe_experts`（out `[batch,seq,hidden]`，v3/generic 移除 `down_proj`）。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_builder.py — 替换原 test_compact_dense_structure 中的 attn 断言，并新增：
def test_fused_dense_attention_and_gateup():
    g = build_graph(dense_meta(), tp_size=1, expand=False)
    types = [o.op_type for o in g.operators]
    assert "attn" in types                       # fused SDPA
    assert "attn_reshape" not in types
    assert "attn_score" not in types and "attn_softmax" not in types and "attn_v" not in types
    assert "gate_up_proj" in types and "up_proj" not in types and "gate_proj" not in types
    attn = next(o for o in g.operators if o.op_type == "attn")
    assert attn.inputs == ["qkv_rot"] and attn.outputs == ["ctx"]
    gu = next(o for o in g.operators if o.op_type == "gate_up_proj")
    assert gu.attrs["out_dim_per_card"] == 512 * 2   # 2*intermediate, tp=1
    silu = next(o for o in g.operators if o.op_type == "silu_mul")
    assert silu.inputs == ["up_gate"] and silu.outputs == ["act"]
```

```python
# tests/test_infershape.py — 替换 test_dense_tp1 的 score 断言：
def test_dense_fused_attention_shapes():
    g = build_graph(meta(), tp_size=1)
    issues = infer_shapes(g, batch=2, seq=64)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensors["ctx"].shape == [2, 64, 8 * 16]        # n_heads_pc * head_dim
    assert g.tensors["up_gate"].shape == [2, 64, 1024]      # 2*intermediate
    assert g.tensors["act"].shape == [2, 64, 512]           # intermediate (half)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_builder.py::test_fused_dense_attention_and_gateup tests/test_infershape.py::test_dense_fused_attention_shapes -v`
Expected: FAIL — 当前无 `attn`/`gate_up_proj` op，shape 断言不满足

- [ ] **Step 3: Write minimal implementation**

在 `src/llmsim/graph/builder.py` 的 `_base_ops` 中替换 attention 五子算子与 MLP：

```python
def _base_ops(meta: ModelMeta, tp_size: int) -> list[Operator]:
    h = meta.hidden_size
    n_out = meta.num_attention_heads + 2 * meta.num_key_value_heads
    qkv_dim = n_out * meta.head_dim
    return [
        Operator("embed", "embedding", ["input_ids"], ["x_embed"],
                 attrs={"vocab": meta.vocab_size, "hidden": h}, layer="embed"),
        Operator("norm_pre", "rmsnorm", ["x_embed"], ["x_pre"],
                 attrs={"hidden": h, "tp": None}, layer="embed"),
        Operator("layer0_qkv", "qkv_proj", ["x_pre"], ["qkv"],
                 attrs={"tp": "column", "dim": qkv_dim,
                        "out_dim_per_card": qkv_dim // tp_size,
                        "num_heads_per_card": meta.num_attention_heads // tp_size,
                        "num_kv_heads_per_card": meta.num_key_value_heads // tp_size,
                        "head_dim": meta.head_dim},
                 layer="layer0"),
        Operator("layer0_rotary", "rotary", ["qkv"], ["qkv_rot"],
                 attrs={"head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_attn", "attn", ["qkv_rot"], ["ctx"],
                 attrs={"tp": "kv_heads", "head_dim": meta.head_dim,
                        "num_heads_per_card": meta.num_attention_heads // tp_size,
                        "num_kv_heads_per_card": meta.num_key_value_heads // tp_size},
                 layer="layer0"),
        Operator("layer0_o_proj", "o_proj", ["ctx"], ["attn_out"],
                 attrs={"tp": "row", "dim": h, "hidden": h}, layer="layer0"),
        Operator("layer0_resid_attn", "residual_add", ["x_pre", "attn_out"], ["y_attn"],
                 attrs={"mode": "attn"}, layer="layer0"),
        Operator("layer0_norm_post", "rmsnorm", ["y_attn"], ["x_post"],
                 attrs={"hidden": h, "tp": None}, layer="layer0"),
        Operator("layer0_gate_up", "gate_up_proj", ["x_post"], ["up_gate"],
                 attrs={"tp": "column", "dim": 2 * meta.intermediate_size,
                        "out_dim_per_card": 2 * meta.intermediate_size // tp_size,
                        "activation": "silu_and_mul"},
                 layer="layer0"),
        Operator("layer0_silu_mul", "silu_mul", ["up_gate"], ["act"],
                 attrs={}, layer="layer0"),
        Operator("layer0_down", "down_proj", ["act"], ["mlp_out"],
                 attrs={"tp": "row", "dim": meta.intermediate_size,
                        "hidden": meta.intermediate_size}, layer="layer0"),
        Operator("layer0_resid_mlp", "residual_add", ["y_attn", "mlp_out"], ["y_mlp"],
                 attrs={"mode": "mlp"}, layer="layer0"),
    ]
```

`_moe_block_ops`（FusedMoE：移除 down_proj，`moe_experts` 输出 hidden）：

```python
def _moe_block_ops(meta: ModelMeta, tp_size: int) -> list[Operator]:
    h = meta.hidden_size
    mi = meta.moe_intermediate_size or meta.intermediate_size
    return [
        Operator("layer0_moe_router", "moe_router", ["x_post"], ["routing"],
                 attrs={"tp": "experts", "num_experts": meta.num_experts or 0,
                        "num_experts_per_card": (meta.num_experts or 0) // tp_size,
                        "num_experts_per_tok": meta.num_experts_per_tok or 1},
                 layer="layer0"),
        Operator("layer0_moe_experts", "moe_experts", ["x_post", "routing"], ["expert_out"],
                 attrs={"tp": "experts", "intermediate": mi, "fused": True,
                        "num_experts_per_card": (meta.num_experts or 0) // tp_size,
                        "hidden_out": h},
                 layer="layer0"),
        Operator("layer0_resid_mlp", "residual_add", ["y_attn", "expert_out"], ["y_mlp"],
                 attrs={"mode": "mlp"}, layer="layer0"),
    ]
```

同步调整 `build_graph` 中 generic MoE 的 keep 过滤（去掉在 up_proj/gate_proj/silu_mul/down_proj 过滤里对 down_proj 的引用，新集合为 `("up_proj", "gate_proj")`——实际两者已不存在，keep 全部 layer0 即可）：

```python
    if meta.is_moe:
        keep = [o for o in g.operators if o.layer != "layer0"
                and not (o.op_type == "residual_add" and o.attrs.get("mode") == "mlp")]
        g.operators = keep
        for op in _moe_block_ops(meta, tp_size):
            if op.name not in {o.name for o in g.operators}:
                g.operators.append(op)
```

`src/llmsim/graph/infershape.py` 的 `_apply` 调整：

```python
    elif ot == "attn":
        n_pc = op.attrs.get("num_heads_per_card", graph.meta.num_attention_heads // tp)
        out(op.outputs[0], [batch, seq, n_pc * hd])
    elif ot == "gate_up_proj":
        out(op.outputs[0], [batch, seq, op.attrs["out_dim_per_card"]])
    elif ot == "silu_mul":
        s = _shape(graph, op.inputs[0])
        out(op.outputs[0], [batch, seq, s[2] // 2] if len(s) >= 3 else list(s))
    elif ot == "moe_experts":
        hidden_out = op.attrs.get("hidden_out", h)
        out(op.outputs[0], [batch, seq, hidden_out])
```

`_EXPECTED_INPUTS` 更新：删除 `attn_reshape`/`attn_score`/`attn_softmax`/`attn_v`/`attn_concat`/`up_proj`/`gate_proj`；加入 `"attn": 1, "gate_up_proj": 1, "silu_mul": 1`。

`src/llmsim/model/profiles/deepseek.py` 的 V3 `build_ops`：FusedMoE（移除中间 down_proj）：

```python
                Operator(f"moe_experts{suffix}", "moe_experts", [t("x_post"), t("routing")],
                         [t("expert_out")],
                         attrs={"intermediate": meta.moe_intermediate_size, "fused": True,
                                "num_experts_per_card": (meta.n_routed_experts or 0) // tp_size,
                                "hidden_out": h},
                         layer=layer),
                Operator(f"moe_residual{suffix}", "residual_add", [t("expert_out"), t("x_post")],
                         [t("y_mlp")], attrs={"mode": "mlp"}, layer=layer),
```
（删除原 V3 的 `moe_down` down_proj 两行；V4 现行结构不变，仅确认无 down_proj。）

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_builder.py tests/test_infershape.py -v`
Expected: PASS。逐个更新仍引用旧 op 的断言（`test_moe_graph` 中 `len(down_proj)==1` → 0；`test_moe_order_down_before_resid` 删除改为 assert residual 在 experts 后；`test_dense_tp2_split` 的 `score` 断言删除、`ctx` 断言 `[1, 4, (8//2)*16]`）。

- [ ] **Step 5: Run full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 157 passed（test_builder/test_infershape 的改写计入，净不降级）

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/graph/builder.py src/llmsim/graph/infershape.py src/llmsim/model/profiles/deepseek.py tests/test_builder.py tests/test_infershape.py
git commit -m "feat: fuse dense attention + gate_up, FusedMoE (remove down_proj)"
```

---

### Task 3: `Operator` → `OperatorSpec` 改名 + 导出

**Files:**
- Modify: `src/llmsim/graph/ir.py`、`src/llmsim/graph/__init__.py`
- Test: `tests/test_layers_spec.py`、`tests/test_ir.py`（断言 `Operator` 别名）

**Interfaces:**
- Consumes: 无（机械改名）。
- Produces: `graph.ir.OperatorSpec`（`Operator = OperatorSpec` 别名保留）；`graph.__init__` 导出 `OperatorSpec, Operator, TensorSpec, Graph`。Task 4/5/6 一律使用 `OperatorSpec` 名称。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ir.py — 追加
from llmsim.graph import OperatorSpec, Operator

def test_operator_spec_rename_and_alias():
    op = OperatorSpec("x", "attn", ["q"], ["c"])
    assert op.name == "x" and op.op_type == "attn"
    assert Operator is OperatorSpec
    op2 = Operator("y", "linear", ["a"], ["b"])
    assert isinstance(op2, OperatorSpec)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_ir.py::test_operator_spec_rename_and_alias -v`
Expected: FAIL — `ModuleNotFoundError: cannot import name 'OperatorSpec' from 'llmsim.graph'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/graph/ir.py
@dataclass
class OperatorSpec:
    name: str
    op_type: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    layer: str | None = None
    certainty: str = "template"

# 保留名称别名（仅改名，非数据流 shim）
Operator = OperatorSpec
```

```python
# src/llmsim/graph/__init__.py
from .ir import Graph, Operator, OperatorSpec, TensorSpec
__all__ = ["Graph", "Operator", "OperatorSpec", "TensorSpec"]
```

同步把全仓库源码与测试中的 `Operator(` 使用改名为 `OperatorSpec(`（`layers.py` 内 `from .ir import Operator` 改为 `from .ir import OperatorSpec` 且 `op_specs() -> list[OperatorSpec]`；`builder.py`/`infershape.py`（类型注解）/`profiles/*.py`/`dump.py`/`trace.py`/`tests/*.py`）。

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest -q`
Expected: 158 passed

- [ ] **Step 5: Commit**

```bash
git add src/llmsim/graph tests
git commit -m "refactor: rename Operator -> OperatorSpec (keep Operator alias)"
```

---

### Task 4: Graph 由 ModelSpec 装配 + 通用稠密装配 + dump/infershape/cli 消费 spec

**Files:**
- Modify: `src/llmsim/graph/ir.py`、`src/llmsim/graph/builder.py`、`src/llmsim/graph/infershape.py`、`src/llmsim/graph/dump.py`、`src/llmsim/graph/trace.py`、`src/llmsim/model/profiles/base.py`、`src/llmsim/model/profiles/generic.py`、`src/llmsim/cli/main.py`
- Delete: `src/llmsim/graph/spec.py`
- Test: `tests/test_ir.py`、`tests/test_spec.py`（改写为 test_ir_assembly）、`tests/test_dump.py`、`tests/test_builder.py`、`tests/test_infershape.py`、`tests/test_cli.py`

**Interfaces:**
- Consumes: Task 1 `ModelSpec/DecodeLayerSpec/LayerSpec 族`；Task 3 `OperatorSpec`。
- Produces: `Graph(meta, spec: ModelSpec, tp_size, expanded, certainty)` + `graph.tensors`/@property + `graph.spec.operators` + `graph.operators` 只读属性（= spec.operators，兼容既有读点但非 shim——保留为便捷属性）；`build_graph(meta, tp_size, expand) -> Graph`（通用稠密/MoE 用语义层装配）；`infer_shapes(spec_q, ...)` 收 `Graph` 且遍历 `g.spec.operators`；`graph_to_dict/write_spec/dump_json/dump_dot` 消费 `g.spec`；删除 `spec.py`/`spec_from_ops`/`flatten_spec`/`add_operator`/`Graph.operators` 字段（换只读属性）。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ir_assembly.py（替代原 test_spec.py 语义）
from llmsim.graph import Graph, TensorSpec, OperatorSpec
from llmsim.graph.builder import build_graph
from llmsim.graph.layers import LinearLayer, NormLayer, VocabEmbeddingLayer, ParallelLmLayer, ModelSpec
from llmsim.graph.infershape import infer_shapes
from llmsim.model.metadata import extract_model_meta

def meta():
    return extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 16, "intermediate_size": 512,
        "vocab_size": 1000, "max_position_embeddings": 512,
    })

def test_graph_is_assembled_from_spec():
    g = build_graph(meta(), tp_size=1, expand=False)
    assert isinstance(g.spec, ModelSpec)
    assert len(g.spec.decode_layers) == 1                 # 折叠
    assert g.spec.decode_layers[0].layer_type == "dense"
    assert [o.op_type for o in g.spec.operators][0] == "embedding"
    assert [o.op_type for o in g.spec.operators][-1] == "softmax"
    assert g.operators == g.spec.operators

def test_build_graph_expand_per_layer_spec():
    g = build_graph(meta(), expand=True)
    assert len(g.spec.decode_layers) == 2
    assert [d.name for d in g.spec.decode_layers] == ["layer0", "layer1"]

def test_graph_tensors_filled_by_infershape():
    g = build_graph(meta(), tp_size=2)
    issues = infer_shapes(g, batch=2, seq=8)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensors["qkv"].shape == [2, 8, (8 + 2 * 8) * 16 // 2]
    assert g.spec.tensors is g.tensors

def test_manual_spec_assembly():
    from llmsim.graph.layers import DecodeLayerSpec, ModelSpec, VocabEmbeddingLayer, WeightSpec
    ms = ModelSpec(id="z", architecture="Z")
    ms.add_embed([VocabEmbeddingLayer("embed", ["input_ids"], ["e"],
                                      weight=WeightSpec("w_emb", [100, 8]))])
    dl = DecodeLayerSpec(name="layer0")
    ms.add_decode_layer(dl)
    g = Graph(meta=meta(), spec=ms)
    assert len(g.operators) == 1
    assert g.operators[0].op_type == "embedding"

def test_spec_module_removed():
    import importlib, pytest
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("llmsim.graph.spec")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_ir_assembly.py -v`
Expected: FAIL — `Graph` 无 `spec` 属性 / `spec` 模块仍存在

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/graph/ir.py（Graph 改造）
from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..model.metadata import DTYPE_BYTES, ModelMeta
if TYPE_CHECKING:
    from .layers import ModelSpec

@dataclass
class TensorSpec: ...   # 不变

@dataclass
class OperatorSpec: ...  # Task 3 已改名

@dataclass
class Graph:
    meta: ModelMeta
    spec: "ModelSpec"
    tp_size: int = 1
    expanded: bool = False
    num_layers: int = 0
    certainty: str = "template"

    def __post_init__(self):
        if not self.num_layers:
            self.num_layers = self.meta.num_hidden_layers

    @property
    def operators(self) -> list[OperatorSpec]:
        return self.spec.operators

    @property
    def tensors(self) -> dict:
        return self.spec.tensors

    def tensor(self, name: str):
        return self.spec.tensors[name]
```

```python
# src/llmsim/graph/builder.py — 通用装配
from .ir import Graph
from .layers import (
    AttentionLayer, DecodeLayerSpec, LinearLayer, MixtureOfExpertsLayer,
    NormLayer, ParallelLmLayer, VocabEmbeddingLayer, ModelSpec, WeightSpec, ParallelSpec,
)

# 命名契约（折叠 vs 展开必须与现有 dump_dot/infershape 断言兼容）：
#   折叠(expand=False)：stream 名不带后缀（x_embed, x_pre, qkv, qkv_rot, ctx,
#       attn_out, y_attn, x_post, up_gate, act, mlp_out, y_mlp），layer 名 "layer0"，attrs["num_layers"]=L。
#   展开(expand=True)：每个 li 独立 DecodeLayerSpec，stream 名带 "_l{i}"
#      （x_pre_l{i}, qkv_l{i}, ..., y_mlp_l{i}），layer 名 f"layer{li}"。
def _stream(spec_name: str, li: int, expand: bool) -> str:
    return f"{spec_name}_l{li}" if expand else spec_name

def _dense_decode_layer(meta, tp_size, li, expand) -> DecodeLayerSpec:
    h = meta.hidden_size
    n_out = meta.num_attention_heads + 2 * meta.num_key_value_heads
    qkv_dim = n_out * meta.head_dim
    p = (lambda s: _stream(s, li, expand))
    inp_pre = "x_embed" if li == 0 else _stream("y_mlp", li - 1, expand)
    x_pre = _stream("x_pre", li, expand)
    layers = [
        NormLayer(f"norm_pre{li}" if expand else "norm_pre",
                  [inp_pre], [x_pre], hidden=h),
        LinearLayer(f"layer{li}_qkv" if expand else "layer0_qkv",
                    [x_pre], [_stream("qkv", li, expand)],
                    op_type="qkv_proj",
                    weight=WeightSpec(f"layer{li}_w_qkv", [qkv_dim, h]),
                    parallel=ParallelSpec(mode="column", out_per_card=qkv_dim // tp_size,
                                          num_heads_per_card=meta.num_attention_heads // tp_size,
                                          num_kv_heads_per_card=meta.num_key_value_heads // tp_size)),
        AttentionLayer(f"layer{li}_attn" if expand else "layer0_attn",
                       [_stream("qkv_rot", li, expand)], [_stream("ctx", li, expand)],
                       impl="sdpa", num_heads=meta.num_attention_heads,
                       num_kv_heads=meta.num_key_value_heads, head_dim=meta.head_dim,
                       parallel=ParallelSpec(mode="kv_heads",
                                             num_heads_per_card=meta.num_attention_heads // tp_size,
                                             num_kv_heads_per_card=meta.num_key_value_heads // tp_size)),
        LinearLayer(f"layer{li}_o" if expand else "layer0_o_proj",
                    [_stream("ctx", li, expand)], [_stream("attn_out", li, expand)],
                    op_type="o_proj",
                    weight=WeightSpec(f"layer{li}_w_o", [h, meta.num_attention_heads * meta.head_dim]),
                    parallel=ParallelSpec(mode="row")),
        LinearLayer(f"layer{li}_gu" if expand else "layer0_gate_up",
                    [x_pre], [p("up_gate")],
                    op_type="gate_up_proj", activation="silu_and_mul",
                    weight=WeightSpec(f"layer{li}_w_gu", [2 * meta.intermediate_size, h]),
                    parallel=ParallelSpec(mode="column",
                                          out_per_card=2 * meta.intermediate_size // tp_size)),
        LinearLayer(f"layer{li}_down" if expand else "layer0_down",
                    [_stream("act", li, expand)], [_stream("mlp_out", li, expand)],
                    op_type="down_proj",
                    weight=WeightSpec(f"layer{li}_w_down", [h, meta.intermediate_size]),
                    parallel=ParallelSpec(mode="row")),
    ]
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0",
                         depth=li, layer_type="dense", num_layers=meta.num_hidden_layers)
    for l in layers:
        dl.add(l)
    return dl
```

（MoE 变体 `_moe_decode_layer`：`norm_pre` + MLA 4 个 Linear + `AttentionLayer(impl="mla")` + `MixtureOfExpertsLayer`（router 由它一并展开）+ residual → 与深度集成一致；`residual_add` 由 `AttentionLayer`/`MixtureOfExpertsLayer` 的 `attrs_extra` 携带 `{"mode": ...}`，或由 builder 显式追加一个残余 LayerSpec——实现者二选一但必须在 `op_specs()` 展开中保留 `residual_add` 与 `mode` 语义（infershape 依赖）。）

为控制篇幅且保证精确，Task 4 的实现以**语义层→kernel 展开由 `LayerSpec.op_specs` 统一产出**、`build_graph` 直接装配上述 structure 为准；`infershape.infer_shapes(g)` 改遍历 `g.operators`（即 `g.spec.operators`），**其余 infershape 规则与 attrs 契约保持 Task 2 版不变**；`dump.py` 的 `graph_to_dict/write_spec/dump_dot` 的 `graph.operators`/`graph.tensors` 读取不变（只读属性已覆盖）；`cli/main.py` 不变（`build_graph`/`write_spec` 仍在）。

`src/llmsim/model/profiles/base.py` `build_graph` 改为装配语义层（Generic 走新建 `builder._generic_spec`；DeepSeek 用 Task 5）：

```python
    def build_graph(self, meta, tp_size, expand):
        from ...graph.builder import assemble_generic
        g = assemble_generic(meta, tp_size, expand)
        return g
```

`builder.py` 新增 `assemble_generic(meta, tp_size, expand) -> Graph`（稠密/MoE 两套语义层模板，供 `build_graph` 与 GenericProfile 共用），并删除 `_base_ops`/`_moe_block_ops`/`build_graph` 旧实现。删除 `src/llmsim/graph/spec.py`，并移除 `dump.py write_spec` 中对 `spec_from_ops` 的引用（改为直接 `dump_spec_json` 化 `g.spec`；`dump_spec_json` 移入 `layers.py` 并适配 `embed/decode_layers/lm_head`），`graph/__init__.py` 增补 `ModelSpec/DecodeLayerSpec/LayerSpec` 族导出。

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_ir_assembly.py tests/test_builder.py tests/test_infershape.py tests/test_dump.py tests/test_cli.py -v`
Expected: PASS。同步改写受影响的既有测试：`test_ir.py`（`Graph(meta=..., spec=...)` 构造、去 `add_operator`）、`test_dump.py::test_dot_edge_direction` 用 `ModelSpec` 装配、原 `test_spec.py` 删除并入 test_ir_assembly。

- [ ] **Step 5: Run full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 158 passed，无 ModuleNotFoundError（`spec` 已删）

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/graph src/llmsim/cli/main.py src/llmsim/model/profiles/base.py src/llmsim/model/profiles/generic.py tests
git rm src/llmsim/graph/spec.py
git commit -m "refactor: Graph assembled from ModelSpec; drop spec.py/spec_from_ops/add_operator"
```

---

### Task 5: DeepSeek profiles 语义层装配（MLA + FusedMoE + V4）

**Files:**
- Modify: `src/llmsim/model/profiles/deepseek.py`、`src/llmsim/graph/builder.py`（`assemble_deepseek` / 分发）
- Test: `tests/test_builder.py`、`tests/test_infershape.py`（DeepSeek 相关断言）

**Interfaces:**
- Consumes: Task 4 的 `Graph`/`ModelSpec`/语义层；Task 4 review 通过时的**附条件**（本任务必须兑现）：
  1. **删除过渡桥** `builder._graph_from_flat_ops`/`_FlatLayer`（builder.py:205-222）与 `profiles/base.py` 的 `build_graph → build_ops → _graph_from_flat_ops` 路由——DeepSeek 一律用真实语义 `LayerSpec`/`DecodeLayerSpec` 装配。
  2. `moe_experts` 显式携带 `hidden_out`（`MixtureOfExpertsLayer.op_specs` 补此行）；修复其 `out_per_card` 死判断（基类只发 `out_dim_per_card`，应直接用 `num_experts_per_card` 取值）。
  3. 恢复 `TensorSpec.producer/consumers` 连边：在 `DecodeLayerSpec.operators`/`ModelSpec.operators` 展开（或 `Graph.__post_init__`）时按 input/output 命名回填，使 `graph.json` 不再输出 `"producer": null, "consumers": []`。
- Produces: `DeepSeekProfile.build_graph` → 语义层装配的 `Graph`（MLA 各 Linear + AttentionLayer(impl=mla)，MoE → MixtureOfExpertsLayer，V4 → AttentionLayer(impl=compressed...)/hc_* 按现有 kernel 集）；`graph.spec.decode_layers` 各 layer_type 正确；DeepSeek `write_spec` 不再全放 `embed_ops`。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_builder.py 追加
def test_deepseek_spec_mla_and_moe_layers():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m, tp_size=2, expand=False)
    assert len(g.spec.decode_layers) == 1
    types = [o.op_type for o in g.spec.operators]
    assert {"mla_q_a", "mla_q_b", "mla_kv_a", "mla_kv_b", "attn_mla",
            "moe_router", "moe_experts"}.issubset(types)
    assert "down_proj" not in types           # FusedMoE
    assert isinstance(g.spec.lm_head[-1].ops if hasattr(g.spec.lm_head[-1], "ops") else g.spec.lm_head[-1], object)

def test_deepseek_expand_layer_specs_one_per_layer():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m, tp_size=1, expand=True)
    assert len(g.spec.decode_layers) == m.num_hidden_layers

def test_v4_semantic_layers():
    v4 = {...DEEPSEEK_V4 同 test_builder 现有...}
    m = extract_model_meta(v4)
    g = build_graph(m, tp_size=1, expand=False)
    types = {o.op_type for o in g.spec.operators}
    assert {"compressor_csa", "compressor_hca", "indexer_topk", "sparse_attn",
            "hc_expand", "hc_collapse", "hash_moe_router"}.issubset(types)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_builder.py -k "deepseek or v4" -v`
Expected: FAIL — 尚无语义层（当前 profile 直接产出 Operators 列表）

- [ ] **Step 3: Write minimal implementation**

`src/llmsim/model/profiles/deepseek.py`：新增 `_mla_decode_layer(meta, tp_size, li, expand)`、`_moe_decode_layer(meta, tp_size, li, expand)`、`_v4_decode_layer(meta, tp_size, li, expand, lt, mlp_type)` 返回 `DecodeLayerSpec`，kernel op 与 attrs 契约沿用 Task 2/现行 infershape；`ArchProfile.build_graph` 由 profiles/__init__ 增加分发：

```python
# src/llmsim/model/profiles/base.py
    def build_graph(self, meta, tp_size, expand):
        from ...graph.builder import assemble_model
        return assemble_model(meta, tp_size, expand)
```

```python
# src/llmsim/graph/builder.py
def assemble_model(meta, tp_size, expand) -> Graph:
    profile = profile_of(meta)
    if profile.family != "generic":
        return profile.build_graph(meta, tp_size, expand)
    return assemble_generic(meta, tp_size, expand)
```

DeepSeek `build_graph` 覆盖：构造 embed(`VocabEmbeddingLayer`)、body `decode_layers`（first_k_dense_replace 的稠密层用 dense 模板；MoE 层用 MLA→MixtureOfExpertsLayer）、lm_head(`NormLayer(norm_final)` + `ParallelLmLayer`)；V4 按 layer_types/mlp 调度分别组装（sliding→`AttentionLayer(impl=sliding)` + Linear qkv/o_proj + MixtureOfExpertsLayer；compressed→hc_expand/AttentionLayer(impl=compressed_sparse_attention)/indexer/sparse_attn/grouped_o_a/o_b/hc_collapse 子层，均按现有 kernel attrs）。

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_builder.py tests/test_infershape.py -v`
Expected: PASS；改写 `test_deepseek_graph_uses_mla_ops`/`test_deepseek_graph_expand_counts_layers`/`test_deepseek_v4_graph_uses_compressor_ops`/`test_deepseek_infershape_no_errors`/`test_deepseek_v4_infershape_no_errors` 以 `g.spec.operators`/`g.spec.decode_layers` 断言。

- [ ] **Step 5: Run full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 158 passed

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/model/profiles/deepseek.py src/llmsim/model/profiles/base.py src/llmsim/model/profiles/__init__.py src/llmsim/graph/builder.py tests/test_builder.py tests/test_infershape.py
git commit -m "feat: DeepSeek profiles assemble semantic-layer Graph (MLA + FusedMoE + V4)"
```

---

### Task 6: 注册中心 + registry 化 infershape + MoE 全算子校准（需求 14）

**Files:**
- Create: `src/llmsim/graph/registry.py`
- Modify: `src/llmsim/graph/infershape.py`、`src/llmsim/model/profiles/__init__.py`、`src/llmsim/graph/builder.py`（LayerRegistry 组装接入）
- Test: `tests/test_registry.py`、`tests/test_infershape_moe_all.py`

**Interfaces:**
- Consumes: Task 1/5 语义层与 kernel op 集。
- Produces: `OpRegistry/OpMeta`、`register_op(op_type, in_arity=None, out_arity=None, default_dtype="bf16", infer=None, help="")`、`_op_registry`；`LayerRegistry/register_layer(layer_type, builder)`；`ModelRegistry/register_model(pattern, profile_cls, family)`；`infer_shapes(g, batch, seq)` registry 驱动；`get_profile`/`profile_for` registry 驱动；MoE/全 op 回归测试（V3/V32/V4 expand 0 error/0 warn）。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_registry.py
from llmsim.graph.registry import register_op, _op_registry, OpMeta

def test_op_register_and_get():
    register_op("my_custom", in_arity=2, default_dtype="fp8")
    m = _op_registry.get("my_custom")
    assert m.in_arity == 2 and m.default_dtype == "fp8"
    assert _op_registry.get("unknown_op") is None

def test_all_known_ops_registered():
    known = {"embedding", "rmsnorm", "qkv_proj", "rotary", "attn", "o_proj",
             "gate_up_proj", "silu_mul", "down_proj", "residual_add",
             "moe_router", "moe_experts", "lm_head", "softmax",
             "mla_q_a", "mla_q_b", "mla_kv_a", "mla_kv_b", "attn_mla", "mla_o_proj",
             "hash_moe_router", "mtp_proj", "mtp_block", "dense_ffn",
             "compressor_csa", "compressor_hca", "indexer_q", "indexer_k",
             "indexer_score", "indexer_topk", "sparse_attn", "grouped_o_a", "o_b",
             "hc_collapse", "hc_expand", "hc_combine", "hyper_head", "attn_sink"}
    assert known.issubset(set(_op_registry.all()))
```

```python
# tests/test_infershape_moe_all.py
import pytest
from llmsim.graph.builder import build_graph
from llmsim.graph.infershape import infer_shapes
from llmsim.model.metadata import extract_model_meta

V3 = {...DeepSeekV3 config...}
V32 = {...DeepSeekV3 + "index_topk": 512, "index_n_heads": 64, "index_head_dim": 128...}
V4 = {...DeepSeekV4 config...}

@pytest.mark.parametrize("cfg", [V3, V32, V4])
def test_all_ops_infershape_zero_issues(cfg):
    m = extract_model_meta(cfg)
    g = build_graph(m, tp_size=2, expand=True)
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    assert [i for i in issues if i.level == "warn"] == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_registry.py tests/test_infershape_moe_all.py -v`
Expected: FAIL — `No module named 'llmsim.graph.registry'`；V32/V4 expand 部分 op 报 error/warn（校准前）

- [ ] **Step 3: Write minimal implementation**

```python
# src/llmsim/graph/registry.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class OpMeta:
    op_type: str
    in_arity: int | None = None
    out_arity: int | None = None
    default_dtype: str = "bf16"
    infer: Callable | None = None
    help: str = ""


class OpRegistry:
    def __init__(self):
        self._ops: dict[str, OpMeta] = {}

    def register(self, meta: OpMeta) -> None:
        self._ops[meta.op_type] = meta

    def get(self, op_type: str) -> OpMeta | None:
        return self._ops.get(op_type)

    def all(self) -> dict[str, OpMeta]:
        return dict(self._ops)

    def deregister(self, op_type: str) -> None:
        self._ops.pop(op_type, None)


_op_registry = OpRegistry()


def register_op(op_type: str, *, in_arity=None, out_arity=None,
                default_dtype="bf16", infer=None, help=""):
    _op_registry.register(OpMeta(op_type, in_arity, out_arity, default_dtype, infer, help))
    return lambda f: f
```

`src/llmsim/graph/infershape.py` 重构为 registry 驱动（删除 `_EXPECTED_INPUTS` 与 `_apply` 巨型分支）：
- `infer_shapes(g, *, batch=1, seq=512)`：`tp=g.tp_size; h=...`（从 `g.meta`）；遍历 `g.operators`（= `g.spec.operators`）；`meta_op = _op_registry.get(op.op_type)`；无 → error `"no registry entry for op_type 'X'"`；有 → 校验 arity；调 `meta_op.infer(g, op, batch, seq, tp, ...)`（shape 填充）；最后 `run_validation(g)`。
- 为全部 kernel op 写 infer 规则函数并按 `register_op(op_type, in_arity=…, infer=_infer_<op>)` 注册（语义与 Task 2/5 attrs 契约一致）。MoE 校准主要修 `moe_router`（float32，num_experts_per_card）、`moe_experts`（out `hidden_out`）、`residual_add`、`hash_moe_router`（float32）。
- `run_validation` 保留（qkv/mla 一致性）。

`src/llmsim/model/profiles/__init__.py`：

```python
from ..graph.registry import register_model, _model_registry

def _register_defaults():
    from ..graph.registry import _model_registry
    if _model_registry._models:      # 幂等
        return
    from .deepseek import V3Profile, V32Profile, V4Profile
    from .generic import GenericProfile
    register_model(r"deepseek(v3|r1|r1_flash).*", V3Profile, family="deepseek_v3")
    register_model(r"deepseekv32.*", V32Profile, family="deepseek_v32")
    register_model(r"deepseekv4.*", V4Profile, family="deepseek_v4")
    register_model(r".*", GenericProfile, family="generic")

_register_defaults()

def get_profile(config: dict) -> ArchProfile:
    from ..graph.registry import _model_registry
    model_type = str(config.get("model_type") or "").lower()
    arch = str((config.get("architectures") or [""])[0]).lower()
    prof = _model_registry.profile_for(model_type, arch)
    return prof or _GENERIC
```

`ModelRegistry`：

```python
class ModelRegistry:
    def __init__(self):
        self._models: list[tuple[str, object, str]] = []
    def register(self, pattern: str, profile_cls, family: str = ""):
        self._models.append((pattern, profile_cls, family))
    def deregister_all(self):
        self._models.clear()
    def profile_for(self, model_type: str, arch: str = "") -> object | None:
        import re
        for pattern, cls, _fam in self._models:
            if re.match(pattern, model_type) or re.match(pattern, arch):
                return cls.for_type(model_type) if hasattr(cls, "for_type") else cls()
        return None
```

`LayerRegistry`（`graph/registry.py` 内）与 `builder.py` 接入：

```python
class LayerRegistry:
    def __init__(self):
        self._builders: dict[str, Callable] = {}
    def register(self, layer_type: str, builder: Callable):
        self._builders[layer_type] = builder
    def builder(self, layer_type: str) -> Callable | None:
        return self._builders.get(layer_type)
    def all(self): return dict(self._builders)

_layer_registry = LayerRegistry()
def register_layer(layer_type: str, builder=None):
    def deco(f):
        _layer_registry.register(layer_type, f)
        return f
    return deco(builder) if builder is not None else deco
```

`builder.py` 用 `_layer_registry.builder(layer_type)` 分发稠密/mla/moe/hash_moe/sliding/compressed 等层模板（deepseek 装配亦改经 LayerRegistry）。

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_registry.py tests/test_infershape_moe_all.py tests/test_infershape.py tests/test_builder.py -v`
Expected: PASS；校准使 V32/V4 expand 也 0 error/0 warn（修 indexer/compressor/sparse_attn/hash_moe 的形状细节）。

- [ ] **Step 5: Run full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: >= 158 passed（新增 2 测试文件计入）

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/graph/registry.py src/llmsim/graph/infershape.py src/llmsim/model/profiles/__init__.py src/llmsim/graph/builder.py tests/test_registry.py tests/test_infershape_moe_all.py
git commit -m "feat: op/layer/model registries; registry-driven infershape; MoE all-op calibration"
```

---

### Task 7: 逐 weight 混合 dtype（需求 13）

**Files:**
- Modify: `src/llmsim/model/quant.py`、`src/llmsim/model/metadata.py`、`src/llmsim/graph/layers.py`（`WeightSpec.dtype` 解析入口）、`src/llmsim/model/stats.py`（WeightComponent 汇总）、`src/llmsim/model/profiles/*.py`（weight 来源）
- Test: `tests/test_mixed_dtype_weights.py`

**Interfaces:**
- Consumes: Task 1 `WeightSpec`；现有 `WeightComponent/WeightStats`。
- Produces: `QuantSpec.layer_dtypes: dict[str,str]`；`ModelMeta` 暴露 dtype 决策（`resolve_weight_dtype(name)`）；`WeightSpec.dtype` 按 4.1 顺序解析；`WeightStats` 汇总来自 ModelSpec 各 `WeightSpec`（单一来源）；`expert_share/bytes_with_quant` 尊重组件显式 dtype；`model.json`/spec 快照含 per-layer dtype。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_mixed_dtype_weights.py
from llmsim.model.metadata import extract_model_meta
from llmsim.model.stats import WeightStats
from llmsim.graph.layers import WeightSpec

CFG = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 8,
    "num_key_value_heads": 8, "vocab_size": 1000, "intermediate_size": 256,
    "moe_intermediate_size": 64, "n_routed_experts": 8, "num_experts_per_tok": 2,
    "first_k_dense_replace": 1, "kv_lora_rank": 8, "q_lora_rank": 16,
    "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8,
    "quantization_config": {
        "quant_method": "fp8",
        "layer_dtypes": {"attention": "bf16", "experts": "fp8_e4m3",
                         "embed": "bf16", "lm_head": "fp16"},
    },
}

def test_layer_dtypes_parsed():
    m = extract_model_meta(CFG)
    assert m.quant.layer_dtypes.get("experts") == "fp8_e4m3"

def test_mixed_dtype_bytes_per_component():
    m = extract_model_meta(CFG)
    ws: WeightStats = m.weight_stats
    by_name = {c.name: c for c in ws.components}
    assert by_name["embed"].dtype == "bf16"
    assert by_name["lm_head"].dtype == "fp16"
    assert by_name["routed_experts"].dtype == "fp8_e4m3"
    assert by_name["mla"].dtype == "bf16"            # attention → layer_dtypes
    # fp8 块量化有 scale 附加：权重字节 > 纯 params*1.0
    assert by_name["routed_experts"].bytes > by_name["routed_experts"].params * 1.0

def test_default_without_layer_dtypes_unchanged():
    cfg = {k: v for k, v in CFG.items()}
    cfg["quantization_config"] = {"quant_method": "fp8"}
    m = extract_model_meta(cfg)
    by_name = {c.name: c for c in m.weight_stats.components}
    assert by_name["mla"].dtype.startswith("fp8")
    assert by_name["embed"].dtype == "bf16"
    assert by_name["lm_head"].dtype == "bf16"

def test_weight_spec_dtype_resolution():
    w = WeightSpec(name="experts.weight", dims=[640, 64])
    w.dtype = "fp8_e4m3"
    assert abs(w.bytes() - 640 * 64 * 1.0) < 1e-9

def test_expert_share_respects_component_dtype():
    m = extract_model_meta(CFG)
    e, ne = m.weight_stats.expert_share(None)
    ee = sum(c.bytes for c in m.weight_stats.components if "expert" in c.name)
    assert abs(e - ee) < 1e-6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_mixed_dtype_weights.py -v`
Expected: FAIL — `QuantSpec` 无 `layer_dtypes`；`WeightComponent.dtype` 未按表解析

- [ ] **Step 3: Write minimal implementation**

`src/llmsim/model/quant.py`：

```python
@dataclass
class QuantSpec:
    ...
    layer_dtypes: dict[str, str] = field(default_factory=dict)   # 新增

    @classmethod
    def from_config(cls, config: dict) -> "QuantSpec":
        ...
        ld = q.get("layer_dtypes") or config.get("layer_dtypes") or {}
        layer_dtypes = {str(k).lower(): str(v).lower() for k, v in ld.items()}
        return cls(..., layer_dtypes=layer_dtypes)

    def dtype_for(self, kind: str) -> str:
        """4.1 决策顺序 #1：config layer_dtypes</p>"""
        return self.layer_dtypes.get(kind, "")
```

`src/llmsim/model/metadata.py`：新增决策助手（挂到 profile 的组件生成用）：

```python
def resolve_component_dtype(meta, name: str, quant_default: str) -> str:
    q = meta.quant
    if name == "embed":
        return "bf16"
    if name == "lm_head":
        return q.layer_dtypes.get("lm_head") or "bf16"
    if "expert" in name:
        return q.layer_dtypes.get("experts") or q.expert_dtype or quant_default
    if name in ("mla", "attention"):
        return q.layer_dtypes.get("attention") or quant_default
    if name in ("dense_ffn", "mlp"):
        return q.layer_dtypes.get("mlp") or quant_default
    if name in ("indexer", "mhc", "compressor_csa", "compressor_hca", "router"):
        return q.layer_dtypes.get(name) or "bf16"
    return q.layer_dtypes.get(name) or quant_default
```

`src/llmsim/model/profiles/*.py` 的 `count()`：每个非 fixed `WeightComponent` 用 `resolve_component_dtype(meta, name, default)` 计算并设 `dtype` 字段与 `bytes=q.bytes_for(params, dtype)`；`fixed_dtype=True` 组件保持现逻辑。`WeightComponent` 语义不变（`dtype` 已可逐组件）。

`src/llmsim/model/stats.py` `expert_share/bytes_with_quant`：改为当 `c.fixed_dtype or c.dtype != "bf16"` 时用 `c.dtype` 直接计算（组件 dtype 权威），否则用传入 quant——按 spec 4.2：

```python
    def bytes_with_quant(self, quant: str) -> float:
        total = 0.0
        for c in self.components:
            dt = c.dtype if (c.fixed_dtype or c.dtype != "bf16") else quant
            total += c.params * DTYPE_BYTES.get(dt, 2.0) + c.scale_bytes
        return total
```
（`expert_share(quant)` 同逻辑；`quant=None` 时 `c.bytes` 不变。）

`src/llmsim/graph/layers.py`：`WeightSpec` 供 `model.json` 快照——`layer_dtype_summary(spec)` 聚合各 embed/decode/lm_head 里 WeightSpec 的 `(name, dtype)`；`dump_spec_json` 加入 `"dtypes": {层名: dtype…}`。

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_mixed_dtype_weights.py tests/test_memory.py tests/test_compute.py -v`
Expected: PASS；默认路径（无 layer_dtypes）与现状字节一致（`test_tp_splits_weights` 等保持）。

- [ ] **Step 5: Run full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: >= 158 passed

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/model/quant.py src/llmsim/model/metadata.py src/llmsim/model/stats.py src/llmsim/model/profiles tests/test_mixed_dtype_weights.py
git commit -m "feat: per-weight mixed dtype via QuantSpec.layer_dtypes (registry default fallback)"
```

---

### Task 8: README / 示例 / 全量回归

**Files:**
- Modify: `README.md`（12-14 需求行 + 语义层 IR/注册中心/混合 dtype 用法）
- Create: `examples/analyze_mixed_dtype.yaml`（layer_dtypes 示例）
- Test: 全量回归 + CLI smoke

- [ ] **Step 1: Write the failing test（CLI smoke 先行构造）**

```bash
mkdir -p examples/models/mixed-dtype
```
`examples/models/mixed-dtype/config.json`（最小 DeepseekV3 + `quantization_config.layer_dtypes`）与 `examples/analyze_mixed_dtype.yaml`（model 指向它）。

```python
# tests/test_cli.py 追加
def test_analyze_mixed_dtype_smoke(capsys):
    from llmsim.cli.main import main
    code = main(["analyze", "-c", "examples/analyze_mixed_dtype.yaml", "-o", "/tmp/llmsim_smoke_md"])
    assert code == 0
    out = capsys.readouterr().out
    assert "[weights]" in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_cli.py::test_analyze_mixed_dtype_smoke -v`
Expected: FAIL — 示例 config 尚未创建 / README 无说明

- [ ] **Step 3: Write minimal implementation（示例 + README 行）**

README 增补：
- 需求表：`12`（语义层 IR：Graph→ModelSpec→DecodeLayerSpec→LayerSpec；fused attn/gate_up/FusedMoE；lm_head→ParallelLmLayer）、`13`（逐 weight 混合 dtype：`quantization_config.layer_dtypes` + 注册中心默认）、`14`（Op/Layer/Model 三注册中心 + registry 化 infershape + MoE 全算子校准）。
- 新用法小节：语义层装配与 `model.json` 层级、注册中心 API 示例、`layer_dtypes` 配置示例。

`examples/analyze_mixed_dtype.yaml`：

```yaml
model: examples/models/mixed-dtype/config.json
backend: h200
framework:
  tp_size: 2
  sampling:
    reasoning_tokens: 128
calib_yaml: src/llmsim/config/calibration.yaml
```

- [ ] **Step 4: Run tests to verify they pass + full regression**

Run: `.venv/bin/python -m pytest -q`（含所有 Task 1-8 新增，期望 >= 165）
Run: `.venv/bin/python -m llmsim analyze -c examples/analyze_mixed_dtype.yaml -o /tmp/llmsim_smoke_md` → exit 0；`report.txt` 含 `[weights]` 且 experts 行 dtype 为 `fp8_e4m3`。
Run: `.venv/bin/python -m llmsim infershape -c examples/analyze_parallel.yaml --expand` → 0 error/0 warn。
Run: `.venv/bin/python -m llmsim gen-deploy -c examples/analyze_mixed_dtype.yaml --framework vllm` → 含 `--tensor-parallel-size 2`。

- [ ] **Step 5: Commit**

```bash
git add README.md examples/analyze_mixed_dtype.yaml examples/models/mixed-dtype/config.json tests/test_cli.py
git commit -m "docs: README reqs 12-14 + mixed-dtype example; full regression"
```

---

## Self-Review Notes（写完后核对）

- Task 4 依赖 Task 1 的 `ModelSpec.operators`/`add_*` 与 Task 3 的 `OperatorSpec`；Task 5 依赖 Task 4 的 `Graph.spec` 与 LayerRegistry（Task 6 才建 LayerRegistry，故 Task 5 先用 `builder.py` 本地分发、Task 6 再改经 `_layer_registry`——接口名一致为 `builder(layer_type)->Callable|None`）。
- `infer_shapes` 签名保持 `(g, *, batch, seq)`，含 Graph 或新的 spec 均取 `g.operators`。
- `dump_spec_json` 在删除 `spec.py` 后改驻 `layers.py`，`dump.py::write_spec` 依 `g.spec` 调用，签名 `write_spec(outdir, g, hardware=None, sampling=None, parallel=None)` 不变。
- `QuantSpec` 增加字段 `layer_dtypes` 属向后兼容（默认空 dict）；现有 embedding/quant 相关测试（`test_quant.py`）不受影响。
