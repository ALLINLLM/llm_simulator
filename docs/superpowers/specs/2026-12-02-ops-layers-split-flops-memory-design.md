# 需求 16+17 设计：运算符拆分为少量 ops_dtype + infer 三件套入类 + 评估从 LayerSpec 权重取数

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> 日期：2026-12-02 | 状态：design v1
> 范围：单独一个 spec + 一个 plan 串行执行（Part A 拆分/归类/类内 infer → Part B 评估接入）

## 1. 目标（Requirements）

- **R16a（拆分独立）**：把 `src/llmsim/graph/layers` 与 `src/llmsim/graph/ops` 拆分为独立包，逐个修正其调用点（builder/infershape/dump/cli/profiles/tests），并修复当前工作树中的循环导入与未定义引用。
- **R16b（少数 ops_dtype）**：把现有 38 个 op_type（字符串 + 注册表）归并为**少数几个 ops_dtype 类别**，同一类别内部用**实例 `name`** 区分布局差异（如 `layer0_qkv`、`layer0_gate_up`）。
- **R16c（infer 三件套统一入类）**：`infer_shapes / infer_flops / infer_memory` 统一收进 `OperatorSpec` 类对象统一管理；`graph/infershape.py` 退化为纯驱动器。
- **R17（评估从 LayerSpec 权重取数）**：模型评估的 **FLOPs** 与 **访存量/显存** 改为从 `LayerSpec` 内 `WeightSpec`（dims/dtype）逐算子计算；权重显存保持 `weight_stats`（亦由 WeightSpec 汇总）为单一来源不再重复。
- **R18（权重由 LayerSpec 承载管理）**：模型的全部权重（`WeightSpec`：name/dims/dtype/params）由 `ModelSpec → DecodeLayerSpec → LayerSpec(WeightSpec)` 层级统一承载；`meta.weight_stats`、参数量、权重显存、FLOPs 全部**从 spec 权重派生**，不再在 profile 侧并行维护一份独立 `count()` 公式（profile 只保留算 sub-tensor 维度/形状的职责）。
- **R19（`infer_memory` = 算子访存量）**：`OperatorSpec.infer_memory` 定义为本算子执行期间的**访存量**（memory traffic：读取输入 + 读取权重 + 写出输出的字节总数，按 dtype 计），用于内存带宽/解码带宽受限分析，**不是**激活驻留占用；激活驻留另按 chunked-prefill/batch 语义估算。

## 2. 现状（基线）

- 已合并基线与既往：需求 12-14 完成（master `2d6d73e`，fix attention 缺乘后 **202 tests 全绿**）。
- 工作树存在**未提交、当前不可运行**的 16/17 雏形：
  - `src/llmsim/comm/quant.py`：`DTYPE_BYTES` + `QuantSpec` 迁出 `model/quant.py`（后者已删）——**方向正确，采纳**。
  - `src/llmsim/graph/ops/base_operator.py`：`OperatorSpec(ABC)`（含 `infer_shapes/infer_flops/infer_memory` 骨架）+ `MatmulOperator`——**方向正确，采纳后重构**。
  - `src/llmsim/graph/ops/__init__.py`：38 行 op_type 表，引用了未定义的 `register_op/_default_dtype/__infer`——**废弃**（归并类别后不再需要）。
  - `src/llmsim/graph/layers/base_layer.py`：LayerSpec 族（WeightSpec/ParallelSpec/基类+语义子层）——**采纳**，`DecodeLayerSpec/ModelSpec` 迁入同包。
  - `src/llmsim/graph/ir.py`：`from . import Operator, OperatorSpec` 导致 **circular import**（16 个测试采集即挂）——**必修**，ir 不再反向 `from . import`。
  - `examples/test/`、`calibration.yaml`(0.45→0.6)、`cli/main.py`(绝对导入)、`memory.py`(dcp/pcp)、`metadata.model_profile` 等——为其他未提交改动，**不纳入本 spec**，实施时保持不破坏（见 §7）。

## 3. 目标架构

### 3.1 包布局（拆分独立）
```
src/llmsim/comm/quant.py               # DTYPE_BYTES + QuantSpec（共享 dtype 口径）【采纳 WIP】
src/llmsim/graph/operators/            # 算子类（少数 ops_dtype 的实现）
    __init__.py                        # create_operator(...) 工厂 + 类别注册 + 默认 dtype 元数据
    base_operator.py                   # OperatorSpec(ABC)：infer_shapes/flops/memory + Operator 别名
    io_operator.py                     # EmbeddingOp / IoOp（gather/topk/indexer/hc_*）
    matrix_operator.py                 # MatmulOperator / BmmOperator
    attention_operator.py              # AttentionOp（sdpa/sliding/mla/sparse 共用）
    moe_operator.py                    # MoERouterOp / MoEExpertsOp
    elementwise_operator.py            # RmsNormOp / SoftmaxOp / RopeOp / ActivationOp(激活/残差/合并)
src/llmsim/graph/layers/               # LayerSpec 族（语义层）
    __init__.py
    base_layer.py                      # WeightSpec/ParallelSpec/LayerSpec 基类 + 语义子层【采纳 WIP】
    model_layer.py                     # DecodeLayerSpec / ModelSpec / layer_dtype_summary / dump_spec_json
src/llmsim/graph/ir.py                 # 仅 TensorSpec + Graph（最底层，禁止反向 import）
src/llmsim/graph/__init__.py           # 仅 re-export 公共 API（Graph/TensorSpec/OperatorSpec/各类 Layer…）
src/llmsim/graph/infershape.py         # 驱动器：infer_shapes + run_validation（问题/断言保留）
src/llmsim/graph/builder.py            # 语义层 → Graph 装配（不变，仅 import 路径更新）
```

依赖方向：`ir ← operators ← layers ← builder/infershape/dump`；`comm/quant` 被 operators/layers/profile 引用；无环。

### 3.2 少数 ops_dtype（R16b）
`OperatorSpec.name` 唯一标识实例，`ops_dtype` 决定计算行为类别。**7 类**（38 个旧 op_type 的归并见映射表）：

| ops_dtype | 归并的旧 op_type | infer_flops 口径（每 token 或每样本） |
|---|---|---|
| `matmul` | qkv_proj, o_proj, gate_up_proj, down_proj, mla_q_a/q_b/kv_a/kv_b, mla_o_proj, dense_ffn, mtp_proj, lm_head（共享 embed 权重则为 io） | `2·fl·tl`（输入 flops = 2×(M·N·K)×激活 batch，FLOPs 统一 ×2） |
| `bmm` | （attn 内 QKᵀ、PV；sparse_attn/grouped 展开） | `2·Σh·s·k·d` |
| `attention` | attn, attn_mla, sliding/sparse_attn 外层 | `4·h_pc·d_h·(s·kv_len)`（decode 乘平均 kv_len） |
| `moe` | moe_router, moe_experts, hash_moe_router | `2·tok·n_topk·h·i`（按 attrs:num_experts_per_tok/intermediate） |
| `norm` | rmsnorm, layernorm | `2·n` |
| `activation` | silu_mul, gelu, softmax, residual_add, hc_combine, hyper_head, attn_sink | `n`~`2n` |
| `io` | embedding, indexer_q/k/score/topk, compressor_csa/hca, hc_collapse/expand, mtp_block | 专用（gather `n`；topk `2·n·k`；compress 按 rate） |

要点：
- `MatmulOperator` 的 `infer_flops` 需要权重维度：由 LayerSpec 展开时经 `attrs["weight_dims"]`（来自 `weight.weight.dims`）下发。
- `AttentionOp` 由 `AttentionLayer(impl=...)` 展开，持有 `num_heads_per_card/head_dim/mla_attrs`。
- 兼容别名：`Operator = OperatorSpec` 保留。
- 旧 `ops/__init__.py` 的 38 行表**删除**；`OpRegistry` 保留但仅承载 `(ops_dtype → default_dtype, 默认 dtype)` 元数据与 `create_operator` 工厂，**不再存 rule 函数**。

### 3.3 infer 三件套统一管理（R16c）
```python
class OperatorSpec(ABC):
    name: str
    ops_dtype: str                       # matmul/bmm/attention/moe/norm/activation/io
    inputs: list[str] = []
    outputs: list[str] = []
    attrs: dict[str, Any] = {}
    layer: str | None = None
    certainty: str = "template"

    def infer_shapes(self, in_shapes: list[list[int] | None]) -> list[list[int] | None]
    def infer_flops(self, in_shapes: list[list[int] | None]) -> float
    def infer_memory(self, in_shapes, in_dtypes, out_shapes, out_dtypes) -> int
        # 访存量（R19）：读入(in_shapes×dtype) + 读权重(attrs 里 weight_dims×weight_dtype)
        #   + 写出(out_shapes×dtype) 的字节总数；无权重算子即 in+out 字节。
```

驱动器 `graph/infershape.py`：
```
for op in g.operators:
    in_shapes = [g.tensors[n].shape or [None] for n in op.inputs]
    op_shapes = op.infer_shapes(in_shapes)      # 校验 + 回填 g.tensors[out].shape
    flops += op.infer_flops(in_shapes)          # 累计到 graph 级
    mem  += op.infer_memory(...)                # 累计激活字节
validate(g)                                     # qkv/mla 一致性等既有断言保留
```
- 删除 `_EXPECTED_INPUTS`、`_apply` 大分支、注册表内 38 个 infer 函数。
- 错误处理：未知 `ops_dtype`、arity 不符、`infer_shapes` 返回长度与 outputs 不符 → 产生 `error` 级 issue（保持现有 `Issue` 报告格式以便 CLI/dot 不变）。

### 3.4 评估从 LayerSpec 权重取数（R17）+ 权重由 LayerSpec 承载（R18）+ 访存量（R19）
- **权重承载（R18）**：`ModelSpec` 增加 `weights`（或 `weight_specs()` 聚合）：从 embed / decode_layers（逐层 `LayerSpec.weight/WeightSpec`）/ lm_head 收集全部 `WeightSpec`；`profile.count(meta)` 从「并行公式」改为「由 spec 权重聚合」——`WeightStats.build` 的 components 由 spec 权重的 `(name, params, dtype, bytes)` 生成；`meta.weight_stats`、`n_params`、`estimate_active_params`、`weights_gb` 均由该单一来源派生。profile 的 `count` 退化为权重维度/形状信息提供方（或被 build_graph 内联）。
- **权重显存**：`compute_memory` 的 `weights_gb` 来自 `meta.weight_stats`（由 spec 权重聚合，`resolve_component_dtype` 统一）；路径不变。
- **访存量（R19）**：`op.infer_memory(...)` 返回该算子**访存量字节**（读输入 + 读权重 + 写输出），供带宽受限分析使用；`activation_gb` 沿用现 chunked-prefill/batch 语义（激活驻留估算），不作 infer_memory 的直接替换。
- **FLOPs**：`compute.py` 改为对 graph 的算子累计：
  - `prefill_flops = matmul(2·s·params/并行) + attention(4·s²·d) + moe(...)` 的逐 op 求和（替换 profile `attention_flops` 与 `active` 比例公式）；
  - `decode_flops_per_token`：`kv_len = kv_base + output_tokens/2`（平均 KV 长度），matmul 用 `s=1`，attention 用 `4·kv_len·d_h·n_pc`。
  - profile 的 `attention_flops/decode_attention_flops` 退役（保留为兜底或移除，按实际调用决定）。
- **校准系数**：`attention_coef`/`utilization` 等 `calib` 形状语义保持，仅上游数值来源改变。

## 4. 数据流
```
meta --builder--> Graph(spec=ModelSpec{embed, decode_layers, lm_head, weights})
spec.weights（WeightSpec 聚合）--> WeightStats --> meta.weight_stats --> weights_gb / n_params   [R18]
spec.operators --> OperatorSpec(name, ops_dtype, inputs, outputs, attrs[weight_dims…])
  ---- infer_shapes ----> TensorSpec.shape 回填（graph.json）
  ---- infer_flops  ----> ComputeResult.prefill_flops / decode_flops_per_token
  ---- infer_memory ----> 算子访存量字节（memory traffic，带宽受限分析）            [R19]
weight_stats（WeightSpec 汇总）----> MemoryResult.weights_gb
```

## 5. 测试策略
- **op 类单测**：每类 × 代表算子 `infer_shapes/flops/memory` 与手算对照（含 BMM、MLA、MoE、sparse；matmul 访存量含权重字节）。
- **registry/工厂**：`create_operator` 按 ops_dtype 产出正确子类；默认 dtype 元数据；未知类别报错。
- **权重承载（R18）**：`ModelSpec.weight_specs()` 汇总 embed/decode_layers/lm_head 的 WeightSpec；`weight_stats` 由 spec 权重聚合后与原 profile `count()` 数值**逐字节一致**（dense/MoE/V3/V32/V4 参数化断言 total_params/total_bytes）。
- **graph 级**：dense/MoE/V3/V32/V4（含 expand）`infer_shapes` 0 error/0 warn（沿用 `test_infershape_moe_all` 参数化）。
- **访存量（R19）**：每类 `infer_memory` 与手算交通量逐 op 比对（matmul=读入+权重+写出；norm/activation=读入+写出）；`memory_traffic_graph(g)` 累计。
- **评估对照**：新增每类 `infer_flops` 与手算公式逐 op 比对的 graph 级测试；decode 用平均 kv_len。
- **存量回归改写**：涉及旧 op_type 字符串/regex、`_apply` 语义、profile flops 断言、dump/dot 名称的测试同步改写（允许）。
- 验收基准：整体 ≥ 当前 201（净不降，新增计入；202 为旧记数，实际基线 201）。

## 6. 不做（YAGNI / 范围外）
- 不新增量化/并行新语义；不动 plan-1 的 DP/EP/CP 语义。
- 不处理工作树中其它无关未提交改动（calibration 0.6、cli 绝对导入、memory dcp/pcp、metadata.model_profile、examples/test 产物）——实施时**不破坏**即可（见 §7 基线与隔离约定）。
- 不引入运行时第三方依赖；torch 仍为 trace 可选。

## 7. 基线与隔离约定（实施时首 Task 处理）
1. **基线修复 Task（红→绿兜底）**：先在当前工作树上恢复可运行：修 `ir.py` 循环导入（移除 `from . import Operator`，ir 仅定义 TensorSpec/Graph）；`comm/quant.py` 作为 `DTYPE_BYTES/QuantSpec` 唯一来源，给 `model/quant.py` 一个 **re-export shim**（`from ..comm.quant import *`），使所有现 202 测试恢复全绿——这样 16/17 以"绿基线"起步，且不触碰用户其它未提交改动。
2. 之后的拆分/归类/评估任务全部在绿基线上 TDD 进行。
3. 每 Task 只动本 spec 列名文件；其它未提交改动保持原样，最终交付时向用户报告其去留。

## 8. 里程碑（Part 划分）
- **Part A（R16）**：基线修复 → operators 包+7 类实现与工厂 → layers 包完整（Decoder/ModelSpec 迁入 + ModelSpec 权重承载 R18 基础）→ ir/__init__/builder/dump 调用修正 → infershape 驱动器化（删 `_apply`）。
- **Part B（R17+R18+R19）**：`weight_stats` 由 spec 权重聚合（R18）→ `infer_flops/infer_memory`（含访存量 R19）逐算子驱动 compute/memory/带宽分析 → decode 平均 kv_len → 评估对照测试 + 全量回归。
