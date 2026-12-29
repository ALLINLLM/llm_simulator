# 需求 16+17 实现计划：运算符拆分（少数 ops_dtype + infer 入类）+ 评估从 LayerSpec 权重取数

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `graph/layers` 与 `graph/ops` 拆成独立包，38 个 op_type 归并为 7 类 `ops_dtype`（实例以 `name` 区分），`infer_shapes/infer_flops/infer_memory` 统一进 `OperatorSpec` 类，并让评估（FLOPs/访存量/显存）从 LayerSpec 的 `WeightSpec` 逐算子取数；模型权重由 LayerSpec 层级统一承载管理（R18），`infer_memory` 定义为算子**访存量**（R19）。

**Architecture:** `graph/operators/` 持有 `OperatorSpec(ABC)` 与 `matmul/bmm/attention/moe/norm/activation/io` 七类实现 + `create_operator` 工厂；`graph/layers/` 持有语义层（WeightSpec/ParallelSpec/LayerSpec 族 + DecodeLayerSpec/ModelSpec）；`graph/ir.py` 只留 TensorSpec/Graph；`infershape.py` 退化为调用 `op.infer_shapes` 的驱动器；`compute/memory` 改由 `op.infer_flops/infer_memory` 累计。

**Tech Stack:** Python 3.12+，dataclasses，ABC，pytest；无第三方运行时依赖。

## Global Constraints

- 基线：当前工作树（未提交 WIP）跑不起来；**Task 1 先把 16 个收集错误清成「202 全绿」绿基线**，之后全部任务在绿基线上 TDD。
- 采纳 WIP 方向：`src/llmsim/comm/quant.py`（`DTYPE_BYTES`+`QuantSpec`）为唯一 dtype 口径来源，`model/quant.py` 做 re-export shim；`graph/layers/base_layer.py` 语义层保留；`graph/ops/base_operator.py` 的 ABC 思路保留但重写。
- 禁止 `graph/ir.py` 反向 `from . import ...`（本轮循环导入根因）；模块间 import 只沿 `ir ← operators ← layers ← builder/infershape/dump` 与 `comm/quant` 被引用的方向。
- 归并语义：`OperatorSpec.op_type` 保留为**只读属性** `attrs["op_type"] or ops_dtype`（dump/dot/graph.json 与既有 `.op_type` 断言的低扰动途径），`ops_dtype` 为 7 类之一。
- 旧 `_EXPECTED_INPUTS`/`_apply` 与注册表 38 个 infer 函数**删除**；`OpRegistry` 改作 `ops_dtype→default_dtype` 元数据。
- FLOPs 统一 ×2（MAC→FLOP）；decode 注意力用 `kv_len=kv_base+output_tokens/2`。
- **R19 访存量**：`infer_memory` = 读入 + 读权重（attrs `weight_dims×weight_dtype`）+ 写出的字节总数（按各 tensor dtype），供带宽分析；**权重显存**保持 `weight_stats` 单一来源（R18：由其从 spec 权重聚合而来）。激活驻留 `activation_gb` 沿用现 chunked 语义，不经 infer_memory。
- 测试命令 `.venv/bin/python -m pytest --re`…（全部 `-q`，仓库根）；每 Task 提交一次（按各 Task Step 给出 add 清单）。
- 不触碰工作树其它未提交改动（`calibration.yaml`0.6、`cli/main.py` 绝对导入、`memory.py` dcp/pcp、`metadata.model_profile`、`examples/test`、`doc/skill_vibe.md`、`.gitignore`）。

---

### Task 0: 建分支与目录

**Files:**
- 无代码改动

- [ ] **Step 1: 建隔离分支**

```bash
git checkout -b feat/ops-layers
```

（当前 HEAD=2d6d73e；未提交改动随分支带走。）

---

### Task 1: 基线修复（把 WIP 树恢复为 202 全绿）

**Files:**
- Modify: `src/llmsim/graph/ir.py`、`src/llmsim/graph/ops/__init__.py`（临时禁用其破坏性 `_register_ops`）
- Create: `src/llmsim/model/quant.py`（shim）
- Test: 全量 `.venv/bin/python -m pytest -q` → 202 passed

**Interfaces:**
- Consumes: 现 WIP 树（`comm/quant.py` 已存在）。
- Produces: 绿基线提交（含 `comm/quant.py` 迁移落盘 + shim + ir 循环导入修复）供后续全部 Task 起步。

- [ ] **Step 1: Write the failing test（现状基线，直接跑全量）**

Run: `.venv/bin/python -m pytest -q`
Expected: FAIL — 「16 errors during collection: ImportError: cannot import name 'Operator' from partially initialized module 'llmsim.graph'」

- [ ] **Step 2: 修 `ir.py` 循环导入**

```python
# src/llmsim/graph/ir.py 顶部改动（其余不变）
from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..comm.quant import DTYPE_BYTES
from ..model.metadata import ModelMeta
if TYPE_CHECKING:
    from .layers import ModelSpec
    from .operators.base_operator import OperatorSpec
```
删除 `from . import Operator, OperatorSpec` 一行；`Graph.operators` 返回注解改 `list["OperatorSpec"]`（字符串注解即可，避免运行时导入）。

- [ ] **Step 3: 创建 `model/quant.py` shim**

```python
# src/llmsim/model/quant.py  （re-export shim：DTYPE_BYTES/QuantSpec 唯一来源在 comm/quant）
from ..comm.quant import DTYPE_BYTES, QuantSpec  # noqa: F401
```

- [ ] **Step 4: 处置 `ops/__init__.py`（临时清空，Task 2 重建）**

把 `src/llmsim/graph/ops/__init__.py` 内容替换为空 `__init__.py`（空文件即可，`_register_ops` 引用的未定义符号先移除）。

- [ ] **Step 5: 验证 202 全绿**

Run: `.venv/bin/python -m pytest -q`
Expected: 202 passed
（若仍有残留报错（如任何还 import `model.quant` 内部符号处），逐个修正让全套回绿。）

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/comm/quant.py src/llmsim/model/quant.py src/llmsim/graph/ir.py src/llmsim/graph/ops/__init__.py
git commit -m "chore: restore green baseline on WIP tree (comm/quant migration + shim + ir circular-import fix)"
```

---

### Task 2: `graph/operators` 包 —— `OperatorSpec(ABC)` + `infer_memory` 默认 + 工厂骨架

**Files:**
- Create: `src/llmsim/graph/operators/base_operator.py`（重写）、`src/llmsim/graph/operators/__init__.py`（重建）
- Test: `tests/test_operator_base.py`

**Interfaces:**
- Consumes: Task 1 绿基线。
- Produces: `OperatorSpec`（字段 name/ops_dtype/inputs/outputs/attrs/layer/certainty；`@property op_type`；`abstract infer_shapes/infer_flops`；`infer_memory` 默认实现）、别名 `Operator = OperatorSpec`、`create_operator(name, ops_dtype, ...)` 工厂（七类注册表，Task 3 填充分类实现，缺类先抛 `ValueError`）。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_operator_base.py
import pytest
from llmsim.graph.operators import create_operator, OperatorSpec, Operator
from llmsim.graph.operators.base_operator import (
    MatmulOperator, BmmOperator, AttentionOp, MoEOp, NormOp, ActivationOp, IoOp,
)

TESTDT = {"bf16": 2.0, "fp8": 1.0}

def test_operator_alias_and_op_type_property():
    o = create_operator("layer0_qkv", "matmul",
                        inputs=["x_pre"], outputs=["qkv"],
                        attrs={"op_type": "qkv_proj"}, layer="layer0")
    assert isinstance(o, OperatorSpec) and Operator is OperatorSpec
    assert o.op_type == "qkv_proj" and o.ops_dtype == "matmul"
    assert o.name == "layer0_qkv"

def test_op_type_falls_back_to_ops_dtype():
    o = create_operator("x", "activation", inputs=["a"], outputs=["b"])
    assert o.op_type == "activation"

def test_factory_unknown_category_raises():
    with pytest.raises(ValueError):
        create_operator("x", "nope")

def test_default_memory_is_read_write_traffic():
    o = create_operator("s", "activation", inputs=["a"], outputs=["b"])
    b = o.infer_memory([[2, 64, 128]], ["bf16"], [[2, 64, 128]], ["bf16"])
    assert b == 2 * 64 * 128 * 2.0 * 2

def test_matmul_memory_includes_weight_traffic():
    o = create_operator("m", "matmul", inputs=["a"], outputs=["b"],
                        attrs={"weight_dims": [128, 64], "weight_dtype": "fp8"})
    b = o.infer_memory([[2, 64, 128]], ["bf16"], [[2, 64, 64]], ["bf16"])
    assert b == 2 * 64 * 128 * 2.0 + 2 * 64 * 64 * 2.0 + 128 * 64 * 1.0

def test_abstract_methods_raise_on_base():
    with pytest.raises(TypeError):
        OperatorSpec("x", "matmul")
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_operator_base.py -v`
Expected: FAIL — `cannot import name 'create_operator' from 'llmsim.graph.operators'`（空 `__init__`）

- [ ] **Step 3: 实现 `operators/base_operator.py`**

```python
# src/llmsim/graph/operators/base_operator.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
from functools import reduce

from ...comm.quant import DTYPE_BYTES


class OperatorSpec(ABC):
    """统一 infer_shapes/infer_flops/infer_memory 的算子基类。

    ops_dtype 决定计算行为类别（matmul/bmm/attention/moe/norm/activation/io），
    name 唯一标识实例；更细的布局（如 qkv_proj）经 attrs["op_type"] 保留。
    """

    def __init__(self, name: str, ops_dtype: str, inputs: list[str] | None = None,
                 outputs: list[str] | None = None, attrs: dict[str, Any] | None = None,
                 layer: str | None = None, certainty: str = "template"):
        self.name = name
        self.ops_dtype = ops_dtype
        self.inputs = list(inputs or [])
        self.outputs = list(outputs or [])
        self.attrs = dict(attrs or {})
        self.layer = layer
        self.certainty = certainty

    @property
    def op_type(self) -> str:
        return str(self.attrs.get("op_type") or self.ops_dtype)

    @abstractmethod
    def infer_shapes(self, in_shapes: list[list[int]]) -> list[list[int]]:
        """输入 tensor shape 列表 → 输出 tensor shape 列表（长度=len(outputs)）。"""

    @abstractmethod
    def infer_flops(self, in_shapes: list[list[int]], ctx: dict | None = None) -> float:
        """ctx: {"tokens": int, "kv_len": int}（decode 阶段由驱动器提供；
        缺省则按 prefill：query=key=seq）。"""

    def infer_memory(self, in_shapes: list[list[int]], in_dtypes: list[str],
                     out_shapes: list[list[int]], out_dtypes: list[str]) -> int:
        """访存量（R19）：读入+写出字节；带权重的子类并入 attrs weight_dims×weight_dtype。"""
        total = 0.0
        for shp, dt in zip(in_shapes, in_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        for shp, dt in zip(out_shapes, out_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        wd = self.attrs.get("weight_dims")
        wdt = self.attrs.get("weight_dtype")
        if wd and wdt:
            total += reduce(lambda x, y: x * y, wd) * DTYPE_BYTES.get(wdt, 2.0)
        return int(total)


Operator = OperatorSpec


class MatmulOperator(OperatorSpec):
    """GEMM：输出 [*in[:0|:-1], N]；flops=2·M·K·N。N 取 attrs.out_dim_per_card
    或 weight_dims[-1] 或 in0[-1]（方阵退路）。"""
    def infer_shapes(self, in_shapes):
        A = in_shapes[0]
        N = int(self.attrs.get("out_dim_per_card")
                or (self.attrs.get("weight_dims") or [0, 0])[-1] or A[-1])
        return [[*A[:-1], N]]

    def infer_flops(self, in_shapes, ctx=None):
        A = in_shapes[0]
        toks = (ctx or {}).get("tokens") or (A[1] if len(A) > 1 else 1)
        M = A[0] * toks
        K = A[-1]
        N = int(self.attrs.get("out_dim_per_card")
                or (self.attrs.get("weight_dims") or [0, 0])[-1] or K)
        return 2.0 * M * K * N


class BmmOperator(OperatorSpec):
    """batched matmul：输出 [*A[:-1], B[-1]]。"""
    def infer_shapes(self, in_shapes):
        A, B = in_shapes
        return [[*A[:-1], B[-1]]]

    def infer_flops(self, in_shapes, ctx=None):
        A, B = in_shapes
        M = reduce(lambda x, y: x * y, A[:-1])
        return 2.0 * M * A[-1] * B[-1]


class AttentionOp(OperatorSpec):
    """fused attention：in[0]=[b, s, k]，out=[b, s, n_pc*hd]；
    flops=4·n_pc·d_h·(q·kv)。q=1（decode）且 kv=ctx.kv_len，否则 q=kv=s。"""
    def infer_shapes(self, in_shapes):
        b, s, _ = in_shapes[0]
        hd = int(self.attrs["head_dim"])
        n_pc = int(self.attrs.get("num_heads_per_card") or 0)
        return [[b, s, n_pc * hd]]

    def infer_flops(self, in_shapes, ctx=None):
        b, s, _ = in_shapes[0]
        d = int(self.attrs["head_dim"])
        n_pc = int(self.attrs.get("num_heads_per_card") or 0)
        if ctx and ctx.get("kv_len"):
            q, kv = 1, int(ctx["kv_len"])
        else:
            q, kv = s, s
        return 4.0 * b * q * kv * n_pc * d


class MoEOp(OperatorSpec):
    """moe_experts：flops=2·tok·n_topk·(3·h·i)。attrs: num_experts_per_tok, intermediate。"""
    def infer_shapes(self, in_shapes):
        return [list(in_shapes[0])]

    def infer_flops(self, in_shapes, ctx=None):
        b, s, h = in_shapes[0]
        toks = b * (ctx.get("tokens", s) if ctx else s)
        topk = int(self.attrs.get("num_experts_per_tok") or 1)
        i = int(self.attrs.get("intermediate") or 0)
        return 2.0 * toks * topk * 3 * h * i


class NormOp(OperatorSpec):
    def infer_shapes(self, in_shapes):
        return [list(in_shapes[0])]

    def infer_flops(self, in_shapes, ctx=None):
        b, s, h = in_shapes[0]
        return 2.0 * b * (ctx.get("tokens", s) if ctx else s) * h


class ActivationOp(OperatorSpec):
    def infer_shapes(self, in_shapes):
        return [list(in_shapes[0])]

    def infer_flops(self, in_shapes, ctx=None):
        b, s, h = in_shapes[0]
        return 2.0 * b * (ctx.get("tokens", s) if ctx else s) * h


class IoOp(OperatorSpec):
    """embedding/indexer/compress 等：形状原样，flops≈逐元素（gather=n）。"""
    def infer_shapes(self, in_shapes):
        return [list(in_shapes[0])]

    def infer_flops(self, in_shapes, ctx=None):
        b, s, h = in_shapes[0]
        return 1.0 * b * (ctx.get("tokens", s) if ctx else s) * h
```

- [ ] **Step 4: 重建 `operators/__init__.py`（工厂）**

```python
# src/llmsim/graph/operators/__init__.py
from __future__ import annotations

from typing import Any

from .base_operator import (
    ActivationOp, AttentionOp, BmmOperator, IoOp, MatmulOperator, MoEOp,
    NormOp, Operator, OperatorSpec,
)

_OPSDTYPE_CLASS = {
    "matmul": MatmulOperator,
    "bmm": BmmOperator,
    "attention": AttentionOp,
    "moe": MoEOp,
    "norm": NormOp,
    "activation": ActivationOp,
    "io": IoOp,
}

DEFAULT_DTYPE = {
    "matmul": "bf16", "bmm": "bf16", "attention": "bf16", "moe": "fp8",
    "norm": "bf16", "activation": "bf16", "io": "bf16",
}


def create_operator(name: str, ops_dtype: str, inputs: list[str] | None = None,
                    outputs: list[str] | None = None, attrs: dict[str, Any] | None = None,
                    layer: str | None = None) -> OperatorSpec:
    cls = _OPSDTYPE_CLASS.get(ops_dtype)
    if cls is None:
        raise ValueError(f"unknown ops_dtype: {ops_dtype!r} "
                         f"(known: {sorted(_OPSDTYPE_CLASS)})")
    return cls(name, ops_dtype, inputs, outputs, attrs, layer)


__all__ = ["OperatorSpec", "Operator", "create_operator", "DEFAULT_DTYPE",
           "MatmulOperator", "BmmOperator", "AttentionOp", "MoEOp",
           "NormOp", "ActivationOp", "IoOp"]
```

同步把 `graph/__init__.py` 的 `from .ops.base_operator import OperatorSpec, Operator` 改为 `from .operators import Operator, OperatorSpec`。

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_operator_base.py -q`
Expected: 5 passed；再跑全量 `.venv/bin/python -m pytest -q`
Expected: 202 passed（Task 2 纯新增，无既有破坏）

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/graph/operators src/llmsim/graph/__init__.py tests/test_operator_base.py
git commit -m "feat: OperatorSpec ABC + matmul/bmm/attention/moe/norm/activation/io classes + create_operator"
```

---

### Task 3: `layers` 包完备化 —— DecodeLayerSpec/ModelSpec 迁入 + `op_specs()` 走工厂

**Files:**
- Create: `src/llmsim/graph/layers/model_layer.py`、`src/llmsim/graph/layers/__init__.py`（重写）
- Modify: `src/llmsim/graph/layers/base_layer.py`（`op_specs()` 改用 `create_operator` 并写 `attrs["op_type"]`）
- Delete: `src/llmsim/graph/layers.py`
- Test: `tests/test_layers_spec.py`、`tests/test_layers_model.py`

**Interfaces:**
- Consumes: Task 2 工厂与七类；现有 `base_layer.py` 语义层（WIP）。
- Produces: `graph/layers/__init__.py` 导出全家；`LayerSpec.op_specs()` → `OperatorSpec`（含 `attrs["op_type"]=<旧 kernel 字符串>`、`attrs["ops_dtype"]`）；`DecodeLayerSpec/ModelSpec/layer_dtype_summary/dump_spec_json` 在 `layers/model_layer.py`；**R18**：`ModelSpec.weight_specs()` 聚合全部 `WeightSpec`，`ModelSpec.weight_stats(meta)` 由 spec 权重生成 `WeightStats`（组件名沿用 embed/layers/norm_final/mla/…按权重 kind 映射）——供 Task 5 替换 profile `count()`。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_layers_model.py
from llmsim.graph.layers import (
    DecodeLayerSpec, ModelSpec, WeightSpec, ParallelSpec, LinearLayer, NormLayer,
)

def test_model_spec_operators_carry_ops_dtype_and_op_type():
    ms = ModelSpec(id="z", architecture="Z")
    ms.add_embed([LinearLayer("embed", ["in"], ["e"], op_type="embedding",
                              weight=WeightSpec("w", [100, 8]),
                              parallel=ParallelSpec())])
    dl = DecodeLayerSpec(name="layer0", depth=0, layer_type="dense")
    dl.add(NormLayer("norm_pre", ["e"], ["p"], hidden=8))
    dl.add(LinearLayer("l0_qkv", ["p"], ["q"], op_type="qkv_proj",
                       weight=WeightSpec("w", [240, 8]),
                       parallel=ParallelSpec(mode="column", out_per_card=240)))
    ms.add_decode_layer(dl)
    ops = ms.operators
    assert [o.ops_dtype for o in ops] == ["matmul", "norm", "matmul"]
    assert [o.op_type for o in ops] == ["embedding", "rmsnorm", "qkv_proj"]
    assert ops[0].attrs["weight_dims"] == [100, 8]

def test_model_spec_carries_weights():
    ms = ModelSpec(id="z", architecture="Z")
    ms.add_embed([LinearLayer("embed", ["in"], ["e"], op_type="embedding",
                              weight=WeightSpec("w", [100, 8]),
                              parallel=ParallelSpec())])
    dl = DecodeLayerSpec(name="layer0", depth=0, layer_type="dense")
    dl.add(LinearLayer("l0_qkv", ["p"], ["q"], op_type="qkv_proj",
                       weight=WeightSpec("w", [240, 8]),
                       parallel=ParallelSpec(mode="column", out_per_card=240)))
    ms.add_decode_layer(dl)
    ws = list(ms.weight_specs())
    assert sorted(w.name for w in ws) == ["w"]
    assert ws[0].flat_params == 240 * 8

def test_linear_layer_matmul_flops():
    from llmsim.graph.operators import create_operator
    ln = LinearLayer("l0_qkv", ["p"], ["q"], op_type="qkv_proj",
                     weight=WeightSpec("w", [240, 8]),
                     parallel=ParallelSpec(mode="column", out_per_card=240))
    (o,) = ln.op_specs()
    assert isinstance(o, create_operator("t", "matmul").__class__)
    assert o.infer_shapes([[2, 64, 8]]) == [[2, 64, 240]]
    assert o.infer_flops([[2, 64, 8]]) == 2 * 2 * 64 * 8 * 240
```

需给 `LinearLayer` 补默认 `op_type`（`__init__` 里没有 `op_type` 时按现 kernel 规则取名）。给 `VocabEmbeddingLayer/ParallelLmLayer/NormLayer/RopeLayer/AttentionLayer/MixtureOfExpertsLayer` 用同样参数化断言补足：`test_<layer>_maps_to_<ops_dtype>`（embedding→io、lm_head→matmul、norm→norm、rotary→activation、attn→attention、moe→moe）。

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_layers_model.py -q`
Expected: FAIL — 尚无 `llmsim.graph.layers` 为包的这些导出 / `ops_dtype` 未写

- [ ] **Step 3: 实现 `layers/model_layer.py`**

把 `src/llmsim/graph/layers.py` 中 `DecodeLayerSpec`、`ModelSpec`、`layer_dtype_summary`、`dump_spec_json` 原样迁入（import 改 `from ..operators import OperatorSpec`、`from ...comm.quant import DTYPE_BYTES`），另加：

```python
def _ops_dtype_for(attr_kind: str, op_type: str) -> str:
    """kernel 字符串 → ops_dtype 归类（38→7 的映射统一入口）。"""
    if op_type == "embedding":
        return "io"
    if op_type == "lm_head":
        return "matmul"
    if op_type in ("mla_q_a", "mla_q_b", "mla_kv_a", "mla_kv_b", "mla_o_proj",
                   "qkv_proj", "o_proj", "gate_up_proj", "down_proj",
                   "dense_ffn", "mtp_proj"):
        return "matmul"
    if op_type in ("attn", "attn_mla", "sparse_attn"):
        return "attention"
    if op_type in ("moe_router", "moe_experts", "hash_moe_router"):
        return "moe"
    if op_type in ("rmsnorm", "layernorm"):
        return "norm"
    if op_type in ("rotary", "silu_mul", "softmax", "residual_add", "gelu",
                   "hc_combine", "hyper_head", "attn_sink",
                   "compressor_csa", "compressor_hca", "hc_collapse", "hc_expand",
                   "indexer_q", "indexer_k", "indexer_score", "indexer_topk",
                   "mtp_block"):
        return "activation" if op_type in (
            "rotary", "silu_mul", "gelu", "residual_add", "hc_combine",
            "hyper_head", "attn_sink") else "io"
    return "io"
```

`layers/__init__.py`：

```python
# src/llmsim/graph/layers/__init__.py
from .base_layer import (
    AttentionLayer, LayerSpec, LinearLayer, MixtureOfExpertsLayer, NormLayer,
    ParallelLmLayer, ParallelSpec, RopeLayer, VocabEmbeddingLayer, WeightSpec,
)
from .model_layer import DecodeLayerSpec, ModelSpec, dump_spec_json, layer_dtype_summary

__all__ = [...]
```

**R18 权重承载**：`model_layer.py` 给 `ModelSpec` 加 `weight_specs()`（遍历 embed/decode_layers/lm_head 的 `LayerSpec.weight`，collapse 时按 `num_layers` 复制并改名带层号）与 `weight_stats(meta)`（把 WeightSpec 聚合成 `WeightComponent`：kind 由 layer 类型映射 `embed/layers(rmsnorm 等)/mla/dense_ffn/routed_experts/router/lm_head/mtp/…`，params=flat_params×num_layers，dtype 取 `resolve_component_dtype(meta, kind, w.dtype)`，bytes 经 `quant.bytes_for`）：

```python
# ModelSpec
def weight_specs(self) -> list["WeightSpec"]:
    out: list[WeightSpec] = []
    for l in self.embed:
        if getattr(l, "weight", None): out.append(l.weight)
    for dl in self.decode_layers:
        for sl in dl.sub_layers:
            w = getattr(sl, "weight", None)
            if w is not None:
                for k in range(dl.num_layers):
                    ww = dataclasses.replace(w, name=f"{w.name}_l{k}" if dl.num_layers > 1 else w.name)
                    out.append(ww)
    for l in self.lm_head:
        if getattr(l, "weight", None): out.append(l.weight)
    return out

def weight_stats(self, meta) -> "WeightStats": ...   # 聚合 → WeightStats.build（组件名/scale_bytes 与 profile.count 一致）
```

`base_layer.py` 的 `LayerSpec.op_specs()` 改为走工厂（并让子类能注 `ops_dtype`）：

```python
from ..operators import create_operator

# LayerSpec 增加属性
#   self.ops_dtype = _ops_dtype_for(...)  —— 由基类 kernel 推导，子类可覆盖

    def op_specs(self) -> list["OperatorSpec"]:
        from .model_layer import _ops_dtype_for
        if not self.attrs_extra.get("op_type") and self.kernel:
            self.attrs_extra["op_type"] = self.kernel
        od = _ops_dtype_for(None, self.attrs_extra.get("op_type") or self.kernel)
        attrs = {"tp": self.parallel.mode, **self.attrs_extra}
        ...  # 沿用既有 out_dim_per_card/head 组装
        return [create_operator(self.name, od, self.inputs, self.outputs, attrs)]
```

（`LinearLayer.op_specs` 等子类在返回前补 `weight_dims/weight_dtype` 等 attrs 即可——现有逻辑不动，只包一层。`builder.py` 的 `_ResidualAddLayer/_GateUpLayer/_MoeRouterLayer` 与 `deepseek._KernelLayer` 同样改走 `create_operator`。）

> **Task 2 遗留（必做于此）**：Task 2 未改 `graph/__init__.py` line2（`from .ops.base_operator import ...`），因为消费方（builder/base_layer/deepseek 直接 `OperatorSpec(...)`）在改写前不允许切到 ABC——本 Task 完成 `op_specs()→create_operator` 改写后，把 `graph/__init__.py` line2 改为 `from .operators import Operator, OperatorSpec` 并删除该行旧的 `ops.base_operator` 导入。

- [ ] **Step 4: 删 `layers.py` 并修正全部导入点**

`grep -rl "graph.layers import\|from .layers import\|from ..layers import" src tests` 列出的文件统一改为 `from llmsim.graph.layers import ...` 或 `from .layers import ...`（`graph/__init__`、`graph/builder`、`graph/dump`、`graph/ir`（仅 TYPE_CHECKING）、`model/profiles/deepseek|generic`、测试）。执行 `rm src/llmsim/graph/layers.py`；`graph/__init__.py` 改为 `from .layers import (...)`（包版），并把 line2 改为 `from .operators import Operator, OperatorSpec`（见上 Note）。

- [ ] **Step 5: 运行测试**

Run: `.venv/bin/python -m pytest tests/test_layers_model.py tests/test_layers_spec.py -q`
Expected: PASS
Run: `.venv/bin/python -m pytest -q`
Expected: 202+new passed（`test_mixed_dtype_weights.py` 中 `graph.layers` 的 import 路径同步为新包即回绿）

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/graph/layers src/llmsim/graph/__init__.py src/llmsim/graph/builder.py src/llmsim/graph/dump.py src/llmsim/graph/ir.py src/llmsim/model/profiles tests
git rm src/llmsim/graph/layers.py
git commit -m "refactor: layers as package (DecodeLayerSpec/ModelSpec in, layers.py out); op_specs via create_operator"
```

---

### Task 4: `infershape.py` 驱动器化（删 `_EXPECTED_INPUTS`/`_apply`/注册表 infer 函数）

**Files:**
- Modify: `src/llmsim/graph/infershape.py`、`src/llmsim/graph/registry.py`
- Test: `tests/test_infershape.py`、`tests/test_registry.py`、`tests/test_infershape_moe_all.py`

**Interfaces:**
- Consumes: Task 3 的 `g.spec.operators`（均为带 `infer_shapes` 的 `OperatorSpec`）。
- Produces: `infer_shapes(g, *, batch=1, seq=512) -> list[Issue]` 语义不变（0 error/0 warn，V3/V32/V4 expand 同样），但内部 `for op in g.operators: shapes=op.infer_shapes(...)`；`compute_flops_graph(g, tokens=, kv_len=)` 与 `memory_traffic_graph(g, batch=, seq=, kv_len=)`（R19）供 Task 5；`run_validation` 保留。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_infershape.py 追加（RED 锚点：注册表不再承载旧 rule 函数）
def test_registry_has_no_legacy_infer_functions():
    from llmsim.graph.registry import _op_registry
    for op_type, m in _op_registry.all().items():
        assert m.infer is None, op_type
```

（此条当前必 FAIL：Task 4 前 `_op_registry` 每个 op 都带 `infer` rule 函数。）另追加回归断言（可为绿，但跨任务锁定行为）：

```python
def test_infershape_structure_via_op_classes():
    g = build_graph(meta(), tp_size=1)
    issues = infer_shapes(g, batch=2, seq=64)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensors["qkv"].shape == [2, 64, (8 + 2 * 4) * 16]
    assert g.tensors["ctx"].shape == [2, 64, 8 * 16]
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_infershape.py::test_registry_has_no_legacy_infer_functions -v`
Expected: FAIL — 首个 `m.infer is not None`

- [ ] **Step 3: 重写 `infershape.py` 核心**

```python
def infer_shapes(g, *, batch=1, seq=512) -> list[Issue]:
    tp = max(g.tp_size, 1)
    issues: list[Issue] = []
    for op in g.operators:
        in_shapes = [_tensor_shape(g, n, batch, seq) for n in op.inputs]
        try:
            out_shapes = op.infer_shapes(in_shapes)
        except Exception as exc:  # noqa: BLE001
            issues.append(Issue(op.name, "error", f"infer_shapes failed: {exc}"))
            continue
        if len(out_shapes) != len(op.outputs):
            issues.append(Issue(op.name, "error",
                                f"expected {len(op.outputs)} outputs, got {len(out_shapes)}"))
            continue
        for n, shp in zip(op.outputs, out_shapes):
            if shp is None:
                continue
            _set_shape(g, n, [row for row in shp])
        issues += _arity_check(op)
    issues += run_validation(g)
    return issues

def _tensor_shape(g, name, batch, seq):
    t = g.tensors.get(name)
    if t is None:
        return [batch, seq, 0]
    if name == "input_ids":
        return [batch, seq, 0]
    return (t.shape if t.shape not in ([], None) else [batch, seq, 0])

def compute_flops_graph(g, *, tokens=1, kv_len=None) -> float:
    total = 0.0
    for op in g.operators:
        in_shapes = [_tensor_shape(g, n, 1, tokens) for n in op.inputs]
        total += op.infer_flops(in_shapes, ctx={"tokens": tokens, "kv_len": kv_len})
    return float(total)

def memory_traffic_graph(g, *, batch=1, seq=512, kv_len=None) -> int:
    """R19：逐算子访存量（读入+读权重+写出）累计。"""
    total = 0
    for op in g.operators:
        in_shapes = [_tensor_shape(g, n, batch, seq) for n in op.inputs]
        in_dtypes = [g.tensors[n].dtype if n in g.tensors else "bf16" for n in op.inputs]
        out_shapes = [g.tensors[n].shape if n in g.tensors and g.tensors[n].shape
                      else [batch, seq, 0] for n in op.outputs]
        out_dtypes = [g.tensors[n].dtype if n in g.tensors else "bf16" for n in op.outputs]
        total += op.infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)
    return int(total)
```

（保留 `run_validation`/`Issue`/issue 报告格式不变；`batch` 用于 input_ids 轴 0。）`registry.py`：`OpMeta` 保留名字段但不再被 infershape 引用 `infer()`；`register_op` 只作元数据登记；删除 ops/__init__ 旧表（已在 Task1 清空）与 infershape 内 38 个 rule 函数与 `_EXPECTED_INPUTS`。

- [ ] **Step 4: 更新受影响测试**

- `tests/test_registry.py`：改写为断言 `_op_registry.all()` 键为 `ops_dtype` 集合（`{"matmul","bmm","attention","moe","norm","activation","io"}`），且 `m.infer is None`。
- `tests/test_infershape_moe_all.py`：保持 0 err/0 warn 参数化断言（V3/V32/V4 expand）——若因 shape 口径微调出现 warn，校准 operator 类的 `infer_shapes`（如 indexer_topk 回 shape、moe_router 输出 `[b,s,n_exp]` 等），使其回到 0/0。

- [ ] **Step 5: 全量验证**

Run: `.venv/bin/python -m pytest -q`
Expected: ≥ 202 passed，且 `test_infershape_moe_all.py` 3 例 0 error/0 warn

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/graph/infershape.py src/llmsim/graph/registry.py tests/test_infershape.py tests/test_registry.py tests/test_infershape_moe_all.py
git commit -m "refactor: infershape as thin driver calling OperatorSpec.infer_*; drop legacy rule table"
```

---

### Task 5: 评估接入 —— compute/memory 改由 infer_flops/infer_memory 取数（需求 17）

**Files:**
- Modify: `src/llmsim/sim/engine.py`（若需要把 graph 传入 compute）、`src/llmsim/sim/compute.py`、`src/llmsim/sim/memory.py`
- Test: `tests/test_compute.py`、`tests/test_memory.py`、`tests/test_engine.py`、`tests/test_deepseek_v3.py`、`tests/test_deepseek_v4.py`

**Interfaces:**
- Consumes: Task 4 的 `compute_flops_graph(g, tokens=, kv_len=)`。
- Produces: `run_analysis(...)` 内可构建 `g = build_graph(meta, tp_size=fw.tp_size)` 后 `compute_flops_graph`；`compute_estimate(..., graph_flops_prefill, graph_flops_decode)` 可选参数覆盖 profile 公式；`decode` 用 `kv_len = kv_base + output_tokens // 2`；**R18**：`meta.weight_stats` 由 `g.spec.weight_stats(meta)` 派生（替换 profile `count()` 公式）；**R19**：`memory_traffic_graph(g)` 累计算子访存量，供带宽分析/报告。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_compute.py 追加（对比手算与 graph 驱动一致）
def test_graph_flops_matches_hand_formula():
    from llmsim.graph.builder import build_graph
    from llmsim.graph.infershape import compute_flops_graph
    from llmsim.model.metadata import extract_model_meta
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 16, "intermediate_size": 512,
        "vocab_size": 1000, "max_position_embeddings": 512,
    })
    g = build_graph(meta, tp_size=1, expand=False)
    fl = compute_flops_graph(g, tokens=64)
    # matmul: qkv/o/gu/down/lm ≈ 2*s*(各 weight fl) ；attention: L*4*n_req*s^2*(n_h)*d_h
    s = 64
    qkv = 2 * s * 128 * 240
    o = 2 * s * 128 * 128
    gu = 2 * s * 128 * 1024
    dd = 2 * s * 128 * 512
    lm = 2 * s * 128 * 1000
    attn = 2 * 4 * s * s * 8 * 16      # layers * QK^T+PV
    assert fl == pytest.approx(2*(qkv + o + gu + dd) + lm + attn)

def test_weight_stats_derived_from_spec():
    from llmsim.graph.builder import build_graph
    from llmsim.model.metadata import extract_model_meta
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 16, "intermediate_size": 512,
        "vocab_size": 1000, "max_position_embeddings": 512,
    })
    g = build_graph(meta, tp_size=1, expand=False)
    ws = g.spec.weight_stats(meta)
    assert ws.total_params == meta.weight_stats.total_params
    assert ws.total_bytes == pytest.approx(meta.weight_stats.total_bytes)

def test_memory_traffic_graph():
    from llmsim.graph.builder import build_graph
    from llmsim.graph.infershape import memory_traffic_graph
    from llmsim.model.metadata import extract_model_meta
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 1, "hidden_size": 128, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 16, "intermediate_size": 512,
        "vocab_size": 1000, "max_position_embeddings": 512,
    })
    g = build_graph(meta, tp_size=1, expand=False)
    assert memory_traffic_graph(g) > 0
```

（此条 RED：当前无 `compute_flops_graph` / `ModelSpec.weight_stats` / `memory_traffic_graph`。）

- [ ] **Step 2: 实现 compute 接入**

`infershape.py` 已有 `compute_flops_graph`。`sim/compute.py` 增加：

```python
from ..graph.builder import build_graph
from ..graph.infershape import compute_flops_graph

def _graph_flops(meta, tokens, kv_len, fw, ep):
    from ..model.metadata import profile_of
    g = build_graph(meta, tp_size=fw.tp_size, expand=False)
    return compute_flops_graph(g, tokens=tokens, kv_len=kv_len)
```

将 `_flops_prefill`/`_flops_decode_token` 的 `base+attention` 组合替换为：

```python
# prefill
flops = _graph_flops(meta, eff_input, None, fw, ep)          # per request per GPU 口径
prefill_flops = int(flops * num_req_replicas / max(fw.tp_size, 1))
# 若 ep>1，moe 部分按 /ep：compute_flops_graph 接受 ep 参数对 ops_dtype=="moe" 的 term /ep
```

（`compute_flops_graph(g, *, tokens, kv_len, tp=1, ep=1)`：matmul/bmm/attention/norm/activation term 除以 `tp`，moe term 除以 `max(min(ep,1),1)`——在 `compute_flops_graph` 内实现缩放，调用方只传 `tp/ep`。）

decode：

```python
kv_len = max(kv_base + output_tokens // 2, 1)
per_tok = _graph_flops(meta, 1, kv_len, fw, ep) / eff_batch        # 每 request
```

原有 `profile.attention_flops/decode_attention_flops` 调用移除；`a_coef` 校准保留作用于 graph flops。

- [ ] **Step 3: 权重承载（R18）+ 访存量（R19）接入**

`engine.py`/`metadata.py`：在 `run_analysis`（graph 构建后）执行 `meta.weight_stats = g.spec.weight_stats(meta)`（**R18**：由 spec 权重派生，取代 `profile.count(meta)` 公式）。保留 `profile.count` 作为纯 fallback（`meta.weight_stats` 为空时）——dense/MoE/V3/V32/V4 两侧结果逐字节一致（Task 5 参数化断言）。

`sim/memory.py` 增加**访存量**（R19，带宽受限分析用，不替换激活驻留）与保留激活驻留估算：

```python
def _memory_traffic_g(g, batch=1, seq=512) -> float:
    from ..graph.infershape import memory_traffic_graph
    return memory_traffic_graph(g, batch=batch, seq=seq) / 1e9   # 每请求 prefill 批次
```

`infershape.py` 增加 `memory_traffic_graph(g, *, batch=1, seq=512) -> int`（`for op: op.infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)` 累计读入+权重+写出）。

`compute_memory` 保持：`weights_gb`（现 `weight_stats` 路径 — 现由 spec 派生）、`kv_gb`、`act_gb`（现 chunked 估算不变）、`overhead_gb`；新增报告 `traffic_gb = _memory_traffic_g(...)` 供带宽分析（可选，若后端无带宽模型则仅记录）。

- [ ] **Step 4: 更新存量评估测试**

按新口径改写：`test_compute.py` 的 prefill/decode 数字断言改为由 `compute_flops_graph` 推导的基准；`test_memory.py` 的 `weights_gb` 迁移为 spec 派生口径（新增 `test_weight_stats_derived_from_spec` 两侧一致断言）；`test_engine.py::test_compute_uses_profile_attention_flops`/`decode...` 两个 monkeypatch 测试改 monkeypatch 为 `graph` 路径（或改测 `compute_flops_graph` 被调用）。`test_deepseek_v3/v4` 若断言 profile 公式数值，改为 graph 驱动基准（净不降）。

- [ ] **Step 5: 全量验证 + CLI 冒烟**

Run: `.venv/bin/python -m pytest -q` → 全绿
Run: `.venv/bin/llmsim analyze -c examples/analyze_parallel.yaml -o /tmp/llmsim_1617` → exit 0，`report.txt` 有 prefill/TTFT/TPOT/throughput、`[memory] weights/activation`
Run: `.venv/bin/llmsim infershape -c examples/analyze_parallel.yaml --expand` → 0 error/0 warn

- [ ] **Step 6: Commit**

```bash
git add src/llmsim/sim/compute.py src/llmsim/sim/memory.py src/llmsim/sim/engine.py src/llmsim/model/metadata.py src/llmsim/graph/infershape.py src/llmsim/model/profiles tests/test_compute.py tests/test_memory.py tests/test_engine.py tests/test_deepseek_v3.py tests/test_deepseek_v4.py
git commit -m "feat: weights carried by LayerSpec (R18), eval FLOPs/traffic from OperatorSpec infer* (req 17)"
```

---

### Task 6: 收尾 —— registry/文档/示例/全量回归

**Files:**
- Modify: `README.md`（16/17 需求行 + ops_dtype/infer 入类/评估口径小节）、`docs/superpowers/plans/2026-12-01-...md`（若需引用）
- Test: 全量 + 3 个 CLI 冒烟

- [ ] **Step 1: 全量 + 冒烟（验收基准）**

Run: `.venv/bin/python -m pytest -q` → 全绿（保守 ≥ 202+，新增计入）
Run: 同 Task 5 Step 5 的 3 个冒烟，逐一记录 exit/数值。

- [ ] **Step 2: 清理确认**

```bash
grep -rn "_EXPECTED_INPUTS\|_apply\b\|profile_of(meta).attention_flops" src | grep -v "__pycache__"
```
Expected: 空
```bash
grep -rn "spec_from_ops\|flatten_spec\|add_tensor\|add_operator" src
```
Expected: 空（只读属性 `operators` 仍可）

- [ ] **Step 3: README 增补**

- 需求表追加：`16`（operators/layers 独立包；38→7 ops_dtype；infer_shapes/flops/memory 入 OperatorSpec 类）、`17`（评估 FLOPs/访存量/显存按 LayerSpec 权重逐算子取数；decode 用平均 kv_len）、`18`（权重由 ModelSpec/LayerSpec 承载管理，weight_stats 由 spec 派生）。
- 新小节：`ops_dtype` 分类表（7 类+name 区分+默认 dtype）、`create_operator` 工厂用法、`OperatorSpec.infer_*` 三件套、「权重承载（ModelSpec.weight_specs/weight_stats 单一来源）」、「评估从权重取数」口径（×2 FLOPs；kv_len=kv_base+out/2；infer_memory=算子访存量）。

- [ ] **Step 4: Commit**

```bash
git add README.md docs/superpowers/plans
git commit -m "docs: reqs 16-17 rows + ops_dtype/infer-in-class/eval-from-weights notes"
```

---

## Self-Review Notes

- Task 2 定义 `compute_flops_graph` 的 `tp/ep` 缩放参数在 Task 5 用到——已在 Task 4 的签名里预留 `tp/ep`；Task 5 的 `_graph_flops` 传 `tp=…, ep=…`；保持签名一致（`compute_flops_graph(g, *, tokens=1, kv_len=None, tp=1, ep=1)`）。
- `MatmulOperator.infer_flops` 里 `ctx["tokens"]` 优先于 `A[1]`——保证 decode（query 轴=1）仍按 tokens=1 计。
- AttentionOp 在 prefill 用 `s` 同时作 q 与 kv，decode 用 `ctx.kv_len`——两个阶段同一方法，统一管理。
- `LayerSpec.op_specs` 经 `_ops_dtype_for` 归类；`attrs["op_type"]` 保留旧细粒度标签，`op_type` 只读属性让 dump/dot/测试低扰动。
- **R18**：`ModelSpec.weight_specs()` 在 collapse（num_layers>1）时逐层复制并改名（`_l{k}`）；`weight_stats(meta)` 聚合必须与 profile `count()` 数值逐字节一致（embed/mla/dense_ffn/routed_experts/router/lm_head/mtp/indexer/… kind 映射表），Task 5 用参数化断言锁一致。
- **R19**：`infer_memory` 默认=读入+写出+（若有）权重字节，供 `memory_traffic_graph` 累计；激活驻留 `activation_gb` 仍走现 chunked 估算，不被访存量替换。
- 若 Task 4 调 V3/V32/V4 expand 到 0 warn 时发现某类 `infer_shapes` 返回值不对应 outputs 长度，属计划允许的算子类校准（在任务内修复并记录 REPORT）。

---

## Task 6 completed

- 2026-12-03 **Task 6 收尾完成**：全量回归 234 passed；CLI 冒烟 `analyze -c examples/analyze_parallel.yaml -o /tmp/llmsim_1617`（exit 0，report 含 prefill/TTFT/TPOT/throughput + `[memory]` weights/activation）、`infershape -c examples/analyze_parallel.yaml --expand`（0 error / 0 warn）。
- 清理确认：`_EXPECTED_INPUTS`/`_apply`/`profile_of(meta).attention_flops` 与 `spec_from_ops`/`flatten_spec`/`add_tensor`/`add_operator` 两组 grep 均为空。
- README：需求表追加 16/17/18/19 行；新增「算子包（graph/operators）与 infer 三件套」「注册中心 API 归并说明」「权重承载与评估口径（R18/R19/需求 17）」小节。
- 已知局限（Task 5 残留，仅记录未修）：折叠图 V4 FLOPs 非均匀调度过计、MoE 权重访存欠计（单 fused 权重维）、rotary/silu 按 tp 过除四舍五入 <1%、`_active_share` 未用。
