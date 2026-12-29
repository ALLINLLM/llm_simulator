# llmsim 实现计划 — Part 2（Tasks 5-9：graph 模块）

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> 接 `2026-11-26-llm-simulator.md`。规范见 `docs/superpowers/specs/2026-11-26-llm-simulator-design.md`。

执行前确认已完成 Task 1-4。

---

### Task 5: 图 IR

**Files:**
- Create: `src/llmsim/graph/__init__.py`
- Create: `src/llmsim/graph/ir.py`
- Test: `tests/test_ir.py`

**Interfaces:**
- Consumes: `ModelMeta`、`DTYPE_BYTES`（from `llmsim.model.metadata`）
- Produces:
  - `TensorSpec` dataclass: `name:str, dtype:str='bf16', shape:list=field(default_factory=list), producer:str|None=None, consumers:list[str]=field(default_factory=list)`；属性 `elem_bytes()->float`, `numel()->int|None`, `size_kb()->float|None`
  - `Operator` dataclass: `name:str, op_type:str, inputs:list[str], outputs:list[str], attrs:dict=field(default_factory=dict), layer:str|None=None, certainty:str='template'`
  - `Graph` dataclass: `meta:ModelMeta, tp_size:int=1, expanded:bool=False, operators:list[Operator]=field(default_factory=list), tensors:dict[str,TensorSpec]=field(default_factory=dict), num_layers:int=0, certainty:str='template'`；方法 `add_tensor(t)`, `add_operator(op)`, `tensor(name)`, `topo_operators()`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_ir.py
from llmsim.graph.ir import TensorSpec, Operator, Graph
from llmsim.model.metadata import ModelMeta

def make_meta():
    return ModelMeta(architecture="LlamaForCausalLM", model_type="llama",
                     num_hidden_layers=2, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=8, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)

def test_tensor_spec():
    t = TensorSpec(name="x", dtype="bf16", shape=[1, 4, 128])
    assert t.numel == 512
    assert t.elem_bytes == 2
    assert abs(t.size_kb - 1.0) < 1e-9

def test_tensor_symbolic_numel_none():
    t = TensorSpec(name="x", shape=[])
    assert t.numel is None and t.size_kb is None

def test_graph_ops():
    g = Graph(meta=make_meta(), tp_size=1, expanded=False, num_layers=2)
    g.add_tensor(TensorSpec("emb", shape=[1, 4, 128]))
    op = Operator("embed", "embedding", ["input_ids"], ["emb"], layer="embed")
    g.add_operator(op)
    assert g.tensor("emb").consumers == ["embed"]
    assert g.topo_operators()[0].op_type == "embedding"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_ir.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 ir.py**

```python
# src/llmsim/graph/__init__.py
from .ir import Graph, Operator, TensorSpec

__all__ = ["Graph", "Operator", "TensorSpec"]
```

```python
# src/llmsim/graph/ir.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..model.metadata import DTYPE_BYTES, ModelMeta


@dataclass
class TensorSpec:
    name: str
    dtype: str = "bf16"
    shape: list = field(default_factory=list)
    producer: str | None = None
    consumers: list[str] = field(default_factory=list)

    @property
    def elem_bytes(self) -> float:
        return float(DTYPE_BYTES.get(self.dtype, 2.0))

    @property
    def numel(self) -> int | None:
        try:
            n = 1
            for d in self.shape:
                n *= int(d)
            return n
        except (TypeError, ValueError):
            return None

    @property
    def size_kb(self) -> float | None:
        n = self.numel
        if n is None:
            return None
        return n * self.elem_bytes / 1024.0


@dataclass
class Operator:
    name: str
    op_type: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    layer: str | None = None
    certainty: str = "template"


@dataclass
class Graph:
    meta: ModelMeta
    tp_size: int = 1
    expanded: bool = False
    operators: list[Operator] = field(default_factory=list)
    tensors: dict[str, TensorSpec] = field(default_factory=dict)
    num_layers: int = 0
    certainty: str = "template"

    def __post_init__(self):
        if not self.num_layers:
            self.num_layers = self.meta.num_hidden_layers

    def add_tensor(self, t: TensorSpec) -> TensorSpec:
        existing = self.tensors.get(t.name)
        if existing is not None:
            return existing
        self.tensors[t.name] = t
        return t

    def add_operator(self, op: Operator) -> None:
        existing_names = {o.name for o in self.operators}
        if op.name in existing_names:
            raise ValueError(f"duplicate operator name: {op.name}")
        self.operators.append(op)
        for out in op.outputs:
            t = self.tensors.get(out)
            if t is not None:
                t.producer = op.name
        for i in op.inputs:
            t = self.tensors.get(i)
            if t is not None and op.name not in t.consumers:
                t.consumers.append(op.name)

    def tensor(self, name: str) -> TensorSpec:
        return self.tensors[name]

    def topo_operators(self) -> list[Operator]:
        return list(self.operators)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_ir.py -q`
Expected: 3 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/graph tests/test_ir.py
git commit -m "feat: add graph IR (TensorSpec/Operator/Graph)"
```

---

### Task 6: 图重建（模板 + 通用降级 + TP 标注）

**Files:**
- Create: `src/llmsim/graph/builder.py`
- Test: `tests/test_builder.py`

**Interfaces:**
- Consumes: `Graph, Operator, TensorSpec`, `ModelMeta`
- Produces:
  - `build_graph(meta: ModelMeta, *, tp_size: int = 1, expand: bool = False) -> Graph`
  - 算子 op_type 集合：`embedding, rmsnorm, qkv_proj, rotary, attn_reshape, attn_score, attn_softmax, attn_v, attn_concat, o_proj, residual_add, silu_mul, up_proj, gate_proj, down_proj, moe_router, moe_experts, lm_head, softmax`
  - attrs 标注：`qkv_proj/up_proj/gate_proj` 带 `{"tp":"column","dim":..,"out_dim_per_card":..}`；`o_proj/down_proj` 带 `{"tp":"row","dim":..}`；`attn_score/attn_v` 带 `{"tp":"kv_heads"}`；`moe*` 带 `{"tp":"experts"}`；qkv 附加 `num_heads_per_card`/`num_kv_heads_per_card`
  - compact 模式 layer0 的 attrs 含 `num_layers`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_builder.py
from llmsim.graph.builder import build_graph
from llmsim.model.metadata import ModelMeta

def dense_meta():
    return ModelMeta(architecture="LlamaForCausalLM", model_type="llama",
                     num_hidden_layers=2, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=8, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)

def moe_meta():
    m = dense_meta()
    m.num_experts = 8
    m.num_experts_per_tok = 2
    m.moe_intermediate_size = 256
    return m

def test_compact_dense_structure():
    g = build_graph(dense_meta(), tp_size=1, expand=False)
    types = [o.op_type for o in g.operators]
    assert types[0] == "embedding"
    assert types[-1] == "softmax"
    assert [o for o in g.operators if o.layer == "lm_head" and o.op_type == "lm_head"]
    for t in ["qkv_proj", "o_proj", "up_proj", "gate_proj", "down_proj", "residual_add"]:
        assert t in types
    layer0 = [o for o in g.operators if o.layer == "layer0"]
    assert layer0 and layer0[0].attrs.get("num_layers") == 2
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    assert qkv.attrs["tp"] == "column"
    oproj = next(o for o in g.operators if o.op_type == "o_proj")
    assert oproj.attrs["tp"] == "row"

def test_expand_multi_layer():
    g = build_graph(dense_meta(), expand=True)
    layers = {o.layer for o in g.operators}
    assert "layer0" in layers and "layer1" in layers

def test_moe_graph():
    g = build_graph(moe_meta(), expand=True)
    types = [o.op_type for o in g.operators]
    assert "moe_router" in types and "moe_experts" in types
    assert "up_proj" not in types

def test_tp_attrs_consistent():
    g = build_graph(dense_meta(), tp_size=2)
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    assert qkv.attrs["out_dim_per_card"] == (8 + 8 * 2) * 16 // 2
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_builder.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 builder.py**

```python
# src/llmsim/graph/builder.py
from __future__ import annotations

from .ir import Graph, Operator, TensorSpec
from ..model.metadata import ModelMeta


def _base_ops(meta: ModelMeta, tp_size: int) -> list[Operator]:
    h = meta.hidden_size
    n_out = meta.num_attention_heads + 2 * meta.num_key_value_heads
    qkv_dim = n_out * meta.head_dim
    return [
        Operator("embed", "embedding", ["input_ids"], ["x"],
                 attrs={"vocab": meta.vocab_size, "hidden": h}, layer="embed"),
        Operator("norm_pre", "rmsnorm", ["x"], ["x_pre"],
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
        Operator("layer0_attn_reshape", "attn_reshape", ["qkv_rot"], ["q", "k", "v"],
                 attrs={"head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_attn_score", "attn_score", ["q", "k"], ["score"],
                 attrs={"tp": "kv_heads", "head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_attn_softmax", "attn_softmax", ["score"], ["score_sm"],
                 attrs={}, layer="layer0"),
        Operator("layer0_attn_v", "attn_v", ["score_sm", "v"], ["ctx"],
                 attrs={"tp": "kv_heads", "head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_attn_concat", "attn_concat", ["ctx"], ["ctx_full"],
                 attrs={"head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_o_proj", "o_proj", ["ctx_full"], ["attn_out"],
                 attrs={"tp": "row", "dim": h}, layer="layer0"),
        Operator("layer0_resid_attn", "residual_add", ["x_pre", "attn_out"], ["x"],
                 attrs={"mode": "attn"}, layer="layer0"),
        Operator("layer0_norm_post", "rmsnorm", ["x"], ["x_post"],
                 attrs={"hidden": h, "tp": None}, layer="layer0"),
        Operator("layer0_up", "up_proj", ["x_post"], ["up"],
                 attrs={"tp": "column", "dim": meta.intermediate_size,
                        "out_dim_per_card": meta.intermediate_size // tp_size},
                 layer="layer0"),
        Operator("layer0_gate", "gate_proj", ["x_post"], ["gate"],
                 attrs={"tp": "column", "dim": meta.intermediate_size,
                        "out_dim_per_card": meta.intermediate_size // tp_size},
                 layer="layer0"),
        Operator("layer0_silu_mul", "silu_mul", ["up", "gate"], ["act"],
                 attrs={}, layer="layer0"),
        Operator("layer0_down", "down_proj", ["act"], ["mlp_out"],
                 attrs={"tp": "row", "dim": meta.intermediate_size}, layer="layer0"),
        Operator("layer0_resid_mlp", "residual_add", ["x", "mlp_out"], ["y"],
                 attrs={"mode": "mlp"}, layer="layer0"),
    ]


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
                 attrs={"tp": "experts", "intermediate": mi,
                        "num_experts_per_card": (meta.num_experts or 0) // tp_size},
                 layer="layer0"),
        Operator("layer0_moe_down", "down_proj", ["expert_out"], ["mlp_out"],
                 attrs={"tp": "row", "dim": mi}, layer="layer0"),
        Operator("layer0_resid_mlp", "residual_add", ["x", "mlp_out"], ["y"],
                 attrs={"mode": "mlp"}, layer="layer0"),
    ]


def build_graph(meta: ModelMeta, *, tp_size: int = 1, expand: bool = False) -> Graph:
    g = Graph(meta=meta, tp_size=tp_size, expanded=expand,
              num_layers=meta.num_hidden_layers)
    g.add_tensor(TensorSpec("input_ids", dtype="int64"))
    for op in _base_ops(meta, tp_size):
        g.add_operator(op)

    if meta.is_moe:
        keep = [o for o in g.operators
                if o.op_type not in ("up_proj", "gate_proj", "silu_mul")]
        g.operators = keep
        for op in _moe_block_ops(meta, tp_size):
            if op.name not in {o.name for o in g.operators}:
                g.operators.append(op)

    g.add_operator(Operator("norm_final", "rmsnorm", ["y"], ["y_n"],
                            attrs={"hidden": meta.hidden_size, "tp": None},
                            layer="lm_head"))
    g.add_operator(Operator("lm_head", "lm_head", ["y_n"], ["logits"],
                            attrs={"vocab": meta.vocab_size, "hidden": meta.hidden_size,
                                   "tp": "column",
                                   "out_dim_per_card": meta.vocab_size // tp_size},
                            layer="lm_head"))
    g.add_operator(Operator("softmax", "softmax", ["logits"], ["probs"], layer="lm_head"))

    if expand:
        first = [o for o in g.operators if o.layer == "layer0"]
        g.operators = [o for o in g.operators if o.layer != "layer0"]
        for li in range(meta.num_hidden_layers):
            for op in first:
                nop = Operator(name=op.name.replace("layer0", f"layer{li}"),
                               op_type=op.op_type, inputs=list(op.inputs),
                               outputs=list(op.outputs), attrs=dict(op.attrs),
                               layer=f"layer{li}", certainty=op.certainty)
                nop.attrs["num_layers"] = meta.num_hidden_layers
                g.operators.append(nop)

    for op in g.operators:
        if op.layer == "layer0" and not expand:
            op.attrs["num_layers"] = meta.num_hidden_layers
    return g
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_builder.py -q`
Expected: 4 passed（若 moe 图断言 `up_proj not in types` 失败，检查 `keep` 过滤；expected 4 以实际为准保持在 4）

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/graph/builder.py tests/test_builder.py
git commit -m "feat: add graph builder with templates and TP attrs"
```

---

### Task 7: infershape 引擎 + 校验报告

**Files:**
- Create: `src/llmsim/graph/infershape.py`
- Test: `tests/test_infershape.py`

**Interfaces:**
- Consumes: `Graph, Operator, TensorSpec`, `build_graph`
- Produces:
  - `ValidationIssue` dataclass: `level:str, op:str, message:str`
  - `infer_shapes(graph: Graph, *, batch:int=1, seq:int=512) -> list[ValidationIssue]`（原地填充；返回校验问题）
  - `run_validation(graph: Graph) -> list[ValidationIssue]`
- shape 规则（TP 感知，用 `graph.tp_size` 与 op.attrs）：
  - `embedding`: [B,S]→[B,S,h]；`rmsnorm/rotary/attn_softmax`: 不变
  - `qkv_proj`: [B,S,`out_dim_per_card`]；`attn_reshape`: q[kB,n_hp,S,hd], k/v[kB,n_kvp,S,hd]
  - `attn_score`: [kB,n_hp,S,S]；`attn_v`: [kB,n_hp,S,hd]；`attn_concat`: [kB,S,n_hp*hd]
  - `o_proj/down_proj`: →[B,S,h]；`up_proj/gate_proj`: [B,S,`out_dim_per_card`]
  - `residual_add`: 与 inputs[1] 形状一致；`silu_mul`: 同 inputs[0]
  - `moe_router`: [B,S,`num_experts_per_card`] (float32)；`moe_experts`: [B,S, intermediate//tp]
  - `lm_head`: [B,S,`out_dim_per_card`] (float32)；`softmax`: 不变 (float32)

- [ ] **Step 1: 写失败测试**

```python
# tests/test_infershape.py
from llmsim.graph.builder import build_graph
from llmsim.graph.infershape import infer_shapes, run_validation
from llmsim.model.metadata import ModelMeta

def meta():
    return ModelMeta(architecture="XForCausalLM", model_type="x",
                     num_hidden_layers=1, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=4, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)

def test_dense_tp1():
    g = build_graph(meta(), tp_size=1)
    issues = infer_shapes(g, batch=2, seq=64)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensor("x").shape == [2, 64, 128]
    assert g.tensor("qkv").shape == [2, 64, (8 + 2 * 4) * 16]
    assert g.tensor("score").shape == [2, 8, 64, 64]
    assert g.tensor("logits").shape == [2, 64, 1000]
    assert g.tensor("probs").shape == [2, 64, 1000]

def test_dense_tp2_split():
    g = build_graph(meta(), tp_size=2)
    infer_shapes(g, batch=1, seq=4)
    assert g.tensor("qkv").shape == [1, 4, (8 + 2 * 4) * 16 // 2]
    assert g.tensor("score").shape == [1, 8 // 2, 4, 4]
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    assert qkv.attrs["num_heads_per_card"] == 4
    assert qkv.attrs["num_kv_heads_per_card"] == 2

def test_validation_catches_bad_input():
    g = build_graph(meta(), tp_size=1)
    g.tensor("qkv").shape = [1, 4, 3]
    issues = run_validation(g)
    assert len([i for i in issues if i.level == "error"]) >= 1
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_infershape.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 infershape.py**

```python
# src/llmsim/graph/infershape.py
from __future__ import annotations

from dataclasses import dataclass

from .ir import Graph, Operator, TensorSpec

_EXPECTED_INPUTS = {
    "embedding": 1, "rmsnorm": 1, "qkv_proj": 1, "rotary": 1, "attn_reshape": 1,
    "attn_score": 2, "attn_softmax": 1, "attn_v": 2, "attn_concat": 1,
    "o_proj": 1, "residual_add": 2, "silu_mul": 2, "up_proj": 1,
    "gate_proj": 1, "down_proj": 1, "moe_router": 1, "moe_experts": 2,
    "lm_head": 1, "softmax": 1,
}


@dataclass
class ValidationIssue:
    level: str  # error | warn | info
    op: str
    message: str


def _set(g: Graph, name: str, shape: list, dtype: str) -> None:
    t = g.tensors.setdefault(name, TensorSpec(name=name))
    t.shape = list(shape)
    t.dtype = dtype


def _shape(g: Graph, name: str) -> list:
    return g.tensors[name].shape


def infer_shapes(graph: Graph, *, batch: int = 1, seq: int = 512) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    tp = graph.tp_size
    h = graph.meta.hidden_size
    nattn = graph.meta.num_attention_heads
    hd = graph.meta.head_dim
    ih = graph.meta.intermediate_size

    _set(graph, "input_ids", [batch, seq], "int64")
    for op in graph.operators:
        exp = _EXPECTED_INPUTS.get(op.op_type)
        if exp is not None and len(op.inputs) != exp:
            issues.append(ValidationIssue("error", op.name,
                          f"expected {exp} inputs, got {len(op.inputs)}"))
            for o in op.outputs:
                _set(graph, o, [], "bf16")
            continue
        try:
            _apply(graph, op, batch, seq, tp, h, nattn, hd, ih)
        except Exception as e:  # noqa: BLE001
            issues.append(ValidationIssue("error", op.name, f"infer failed: {e}"))
    issues += run_validation(graph)
    return issues


def _apply(graph: Graph, op: Operator, batch, seq, tp, h, nattn, hd, ih) -> None:
    ot = op.op_type
    n_hp = op.attrs.get("num_heads_per_card", nattn // tp)
    n_kvp = op.attrs.get("num_kv_heads_per_card", graph.meta.num_key_value_heads // tp)
    def out(name, shape, dtype="bf16"):
        _set(graph, name, shape, dtype)
    if ot == "embedding":
        out(op.outputs[0], [batch, seq, h])
    elif ot in ("rmsnorm", "rotary", "attn_softmax"):
        out(op.outputs[0], list(_shape(graph, op.inputs[0])))
    elif ot == "qkv_proj":
        out(op.outputs[0], [batch, seq, op.attrs["out_dim_per_card"]])
    elif ot == "attn_reshape":
        _set(graph, op.outputs[0], [batch, n_hp, seq, hd])
        _set(graph, op.outputs[1], [batch, n_kvp, seq, hd])
        _set(graph, op.outputs[2], [batch, n_kvp, seq, hd])
    elif ot == "attn_score":
        out(op.outputs[0], [batch, n_hp, seq, seq])
    elif ot == "attn_v":
        out(op.outputs[0], [batch, n_hp, seq, hd])
    elif ot == "attn_concat":
        out(op.outputs[0], [batch, seq, n_hp * hd])
    elif ot in ("o_proj", "down_proj"):
        out(op.outputs[0], [batch, seq, h])
    elif ot == "residual_add":
        s = _shape(graph, op.inputs[1])
        out(op.outputs[0], list(s) if len(s) >= 3 else list(s))
    elif ot in ("up_proj", "gate_proj"):
        out(op.outputs[0], [batch, seq, op.attrs["out_dim_per_card"]])
    elif ot == "silu_mul":
        out(op.outputs[0], list(_shape(graph, op.inputs[0])))
    elif ot == "moe_router":
        out(op.outputs[0], [batch, seq, op.attrs.get("num_experts_per_card", 0)], "float32")
    elif ot == "moe_experts":
        mi = op.attrs.get("intermediate", ih)
        out(op.outputs[0], [batch, seq, mi // tp])
    elif ot == "lm_head":
        out(op.outputs[0], [batch, seq, op.attrs.get("out_dim_per_card", graph.meta.vocab_size // tp)], "float32")
    elif ot == "softmax":
        out(op.outputs[0], list(_shape(graph, op.inputs[0])), "float32")
    else:
        raise ValueError(f"no infer rule for op_type '{ot}'")


def run_validation(graph: Graph) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for op in graph.operators:
        for inp in op.inputs:
            t = graph.tensors.get(inp)
            if t is None or not t.shape:
                issues.append(ValidationIssue("warn", op.name,
                              f"input '{inp}' unresolved"))
        for out_name in op.outputs:
            t = graph.tensors.get(out_name)
            if t is not None and not t.shape:
                issues.append(ValidationIssue("warn", op.name,
                              f"output '{out_name}' unresolved"))
    for op in graph.operators:
        if op.op_type == "qkv_proj":
            t = graph.tensors.get(op.outputs[0])
            expect = graph.meta.num_attention_heads + 2 * graph.meta.num_key_value_heads
            dim = t.shape[-1] if (t and t.shape and t.shape[-1] != "") else None
            if dim is not None and dim % expect != 0:
                issues.append(ValidationIssue("error", op.name,
                              f"qkv last dim {dim} not multiple of heads+2*kvheads ({expect})"))
    return issues
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_infershape.py -q`
Expected: 3 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/graph/infershape.py tests/test_infershape.py
git commit -m "feat: add infershape engine and validation"
```

---

### Task 8: 图 dump（JSON + DOT）

**Files:**
- Create: `src/llmsim/graph/dump.py`
- Test: `tests/test_dump.py`

**Interfaces:**
- Consumes: `Graph`, `dataclass_dict`
- Produces:
  - `graph_to_dict(graph: Graph, issues=None) -> dict`
  - `dump_json(graph: Graph, out_dir, issues=None) -> Path`（写 `graph.json`）
  - `dump_dot(graph: Graph, out_dir) -> Path`（写 `graph.dot`）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_dump.py
import json
from llmsim.graph.builder import build_graph
from llmsim.graph.infershape import infer_shapes
from llmsim.graph.dump import graph_to_dict, dump_json, dump_dot
from llmsim.model.metadata import ModelMeta

def meta():
    return ModelMeta(architecture="YForCausalLM", model_type="y",
                     num_hidden_layers=1, hidden_size=64, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, intermediate_size=256,
                     vocab_size=500, max_position_embeddings=512)

def test_graph_dict_structure(tmp_path):
    g = build_graph(meta(), tp_size=1)
    infer_shapes(g, batch=1, seq=8)
    d = graph_to_dict(g)
    assert "operators" in d and "tensors" in d and "meta" in d
    assert d["tp_size"] == 1

def test_dump_json_dot(tmp_path):
    g = build_graph(meta(), tp_size=2)
    infer_shapes(g, batch=2, seq=16)
    j = dump_json(g, tmp_path)
    assert j.exists() and json.loads(j.read_text())["tp_size"] == 2
    dot = dump_dot(g, tmp_path)
    assert dot.exists()
    text = dot.read_text()
    assert text.startswith("digraph")
    assert "qkv_proj" in text and ("->" in text)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_dump.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 dump.py**

```python
# src/llmsim/graph/dump.py
from __future__ import annotations

from pathlib import Path

from .ir import Graph
from ..util.io import dataclass_dict, dump_json as _dump_json


def graph_to_dict(graph: Graph, issues=None) -> dict:
    ops = []
    for op in graph.operators:
        entry = dataclass_dict(op)
        entry["inputs"] = [{"name": i, "shape": list(graph.tensors[i].shape),
                            "dtype": graph.tensors[i].dtype} for i in op.inputs]
        entry["outputs"] = [{"name": o, "shape": list(graph.tensors[o].shape),
                             "dtype": graph.tensors[o].dtype} for o in op.outputs]
        ops.append(entry)
    tensors = {name: {"shape": list(t.shape), "dtype": t.dtype,
                      "size_kb": t.size_kb, "producer": t.producer,
                      "consumers": list(t.consumers)}
               for name, t in graph.tensors.items()}
    return {
        "model": dataclass_dict(graph.meta),
        "tp_size": graph.tp_size,
        "expanded": graph.expanded,
        "num_layers": graph.num_layers,
        "certainty": graph.certainty,
        "operators": ops,
        "tensors": tensors,
        "issues": [{"level": i.level, "op": i.op, "message": i.message}
                   for i in (issues or [])],
    }


def dump_json(graph: Graph, out_dir, issues=None) -> Path:
    return _dump_json(graph_to_dict(graph, issues), Path(out_dir) / "graph.json")


def dump_dot(graph: Graph, out_dir) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "graph.dot"
    lines = ["digraph llmsim {"]
    for tname, t in graph.tensors.items():
        shape = "x".join(str(s) for s in t.shape) or "?"
        lines.append(f'  "{tname}" [shape=box, label="{tname}\\n[{shape}] {t.dtype}"];')
    for op in graph.operators:
        lines.append(f'  "{op.name}" [label="{op.name}\\n{op.op_type}"];')
        for t in op.inputs:
            lines.append(f'  "{op.name}" -> "{t}";')
        for t in op.outputs:
            lines.append(f'  "{t}" -> "{op.name}";')
    lines.append("}")
    path.write_text("\n".join(lines))
    return path
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_dump.py -q`
Expected: 2 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/graph/dump.py tests/test_dump.py
git commit -m "feat: add graph JSON/DOT dump"
```

---

### Task 9: 可选 torch trace 交叉验证

**Files:**
- Create: `src/llmsim/graph/trace.py`
- Test: `tests/test_trace.py`

**Interfaces:**
- Consumes: `Graph`, `ValidationIssue`, `OptionalDependencyError`
- Produces:
  - `trace_model_shapes(meta, model_path: str) -> dict | None`
  - `compare_with_trace(graph, traced, issues) -> list[ValidationIssue]`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_trace.py
from llmsim.graph.trace import compare_with_trace

def test_compare_no_error_on_missing_trace():
    assert compare_with_trace(None, None, []) == []
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_trace.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 trace.py**

```python
# src/llmsim/graph/trace.py
from __future__ import annotations

from .infershape import ValidationIssue
from ..util.io import OptionalDependencyError


def trace_model_shapes(meta, model_path: str):
    """Best effort: load local model with torch, dummy fwd, capture module output shapes.
    Returns {module_name: (dims...)}; any failure returns None."""
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM as _AM  # type: ignore
    except ImportError as e:
        raise OptionalDependencyError(
            "torch/transformers not installed for trace; install [trace]") from e
    try:
        model = _AM.from_pretrained(model_path, torch_dtype="auto")
        captured: dict[str, tuple] = {}

        def make_hook(name):
            def hook(_mod, _inp, out):
                if hasattr(out, "shape"):
                    captured[name] = tuple(out.shape)
            return hook

        hooks = []
        for mod_name, mod in model.named_modules():
            hooks.append(mod.register_forward_hook(make_hook(mod_name)))
        dummy = torch.ones((1, 8), dtype=torch.long)
        with torch.no_grad():
            model(dummy)
        for h in hooks:
            h.remove()
        return captured
    except Exception:  # noqa: BLE001
        return None


def compare_with_trace(graph, traced, issues) -> list[ValidationIssue]:
    if graph is None or traced is None or not hasattr(graph, "operators"):
        return []
    out: list[ValidationIssue] = []
    norm = {"embedding": "embed_tokens", "lm_head": "lm_head", "softmax": "lm_head"}
    for op in graph.operators:
        want = norm.get(op.op_type, op.op_type)
        matched = any(want in key or key.endswith(want) for key in traced)
        if not matched:
            out.append(ValidationIssue("info", op.name,
                       f"no trace module matched '{want}'"))
    return out
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_trace.py -q`
Expected: 1 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/graph/trace.py tests/test_trace.py
git commit -m "feat: add optional torch trace cross-validation"
```
