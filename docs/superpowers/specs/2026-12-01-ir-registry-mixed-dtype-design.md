# 需求 12-14 设计：IR 装配重构(DecodeLayerSpec/LayerSpec/OperatorSpec) + 算子融合 + 注册中心 + infershape 校准 + 逐 weight 混合 dtype

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

## 1. 背景与目标

基于已合并的 Plan 1（需求 10-11，`52c2e13`，157 测试通过），本设计覆盖需求 12/13/14，以一个 spec + 一个 plan 分三部分实现：

- **需求 12（Part 1）**：融合 attention 内部算子（`attn_score`/`attn_softmax`/`attn_v`/`attn_concat`）为单个 fused 算子，`gate_proj`+`up_proj` 合并为 `gate_up_proj`；参考 vLLM/sglang 把图能力**语义化分层**：所有矩阵乘封装为 `LinearLayer`（承载 weight 元数据 + 权重并行切分），另有 `NormLayer`/`RopeLayer`/`VocabEmbeddingLayer`/`ParallelLmLayer`/`AttentionLayer`/`MixtureOfExpertsLayer` 等语义层原语（基类 `LayerSpec`，承载并行切分）；`Operator` 改名 `OperatorSpec`；IR 装配统一为 **Graph → ModelSpec → DecodeLayerSpec → LayerSpec → OperatorSpec**，全部收敛（`DecodeLayerSpec` 由原 `LayerSpec` 改名，`LayerSpec` 名让给语义层原语基类），**删除旧平面数据流兼容层**。
- **需求 13（Part 3）**：不同算子/权重类型的**混合 dtype**（部分 bf16 / fp16 / fp8 等）——dtype 挂载到每个 `WeightSpec`（config per-op dtype 表 + 算子注册中心默认）。
- **需求 14（Part 2）**：算子 / layer / model 的**注册管理独立**为注册中心模块；**所有算子**（含 MoE 模块）的 infershape 功能校准。

三个部分共享 IR 与注册中心（dtype 默认值挂在 OpRegistry 上），串行执行：Part 1 → Part 2 → Part 3。

## 2. Part 1：IR 装配重构与语义层原语 + 算子融合

### 2.1 架构层级：Graph → ModelSpec → DecodeLayerSpec → LayerSpec → OperatorSpec

`operator` 只存在于各 `LayerSpec` 原语的 `op_specs()` 展开中；`ModelSpec` 是装配载体；`Graph` 是顶层容器。这是**唯一**数据流路径。

```
Graph                                 顶层容器（持有 spec，算子唯一来源）
 ├─ meta: ModelMeta
 ├─ spec: ModelSpec
 ├─ tp_size / expanded / certainty
 └─ parallel / hardware / sampling：只读属性，转发到 spec.*（单一来源在 ModelSpec）

ModelSpec                             装配载体
 ├─ id / architecture / config_path / meta
 ├─ embed:        list[LayerSpec]      ← 模型头段（VocabEmbeddingLayer + NormLayer）
 ├─ decode_layers:list[DecodeLayerSpec]← body 层（原 layers）
 ├─ lm_head:      list[LayerSpec]      ← 输出段（NormLayer + ParallelLmLayer）
 ├─ parallel / hardware / sampling
 ├─ tensors:      dict[str, TensorSpec]← 张量 shape/dtype 表（infershape 填充）
 └─ operators（只读顶序属性）= embed + 各 decode_layer 展平 + lm_head

DecodeLayerSpec                        ← 原 LayerSpec 改名（一个 decoder 层容器）
 ├─ name / depth / layer_type / num_layers / params
 ├─ sub_layers:   list[LayerSpec]      ← 语义层原语序列
 └─ operators（只读顶序属性）= 各 sub_layer.op_specs() 展平

LayerSpec                              ← 语义层原语基类（承载权重元数据 + 并行切分）
 ├─ name / inputs / outputs
 ├─ parallel: ParallelSpec
 └─ op_specs() -> list[OperatorSpec]   ← 展开为 kernel 执行算子

OperatorSpec                           ← 原 Operator 改名（保留 `Operator = OperatorSpec` 名称别名）
 ├─ name / op_type / inputs / outputs / attrs / layer / certainty (默认 "template")
```

**代码组织**：
- `graph/ir.py`：底层基础 —— `TensorSpec`、`OperatorSpec`、`Graph`；`graph/spec.py` 删除。
- `graph/layers.py`：语义层原语 —— `WeightSpec`、`ParallelSpec`、`LayerSpec`（基类 + `LinearLayer`/`VocabEmbeddingLayer`/`ParallelLmLayer`/`NormLayer`/`RopeLayer`/`AttentionLayer`/`MixtureOfExpertsLayer` 子类）、`DecodeLayerSpec`、`ModelSpec`。
- 模块解耦：`layers.py` 从 `ir.py` import `OperatorSpec`；`ir.py`/`Graph` 对 `ModelSpec` 用 `TYPE_CHECKING` 前向引用（不循环导入）。
- `graph/__init__.py` 导出：`Graph, ModelSpec, DecodeLayerSpec, LayerSpec, LinearLayer, VocabEmbeddingLayer, ParallelLmLayer, NormLayer, RopeLayer, AttentionLayer, MixtureOfExpertsLayer, OperatorSpec, TensorSpec`。

**语义层原语与权重元数据**
```python
# graph/layers.py
@dataclass
class WeightSpec:                       # 每个权重自带的 dtype（Part 3 载体）
    name: str
    dims: list[int]                     # 未切分维度
    dtype: str = "bf16"                 # 逐 weight 混合 dtype
    params: int = 0
    scale_type: str = "per_channel"     # 量化 scale/块元数据精简
    @property flat_params / bytes(DTYPE_BYTES) …

@dataclass
class ParallelSpec:                     # 权重并行切分
    mode: str = "none"                  # column | row | kv_heads | experts | none
    axis: int = 0
    out_per_card: int | None = None     # 切分后单卡输出维度
    num_heads_per_card: int | None = None
    reduce: str = "allreduce"           # 通信原语近似标注（allreduce/allgather）

@dataclass
class LayerSpec:                        # 语义层原语基类
    name: str
    inputs: list[str]
    outputs: list[str]
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    def op_specs(self) -> list[OperatorSpec]: ...

class LinearLayer(LayerSpec):           # 所有矩阵乘（qkv/o_proj/mla 全家/gate_up/down/lm 之外）
    weight: WeightSpec
    bias: WeightSpec | None = None
    activation: str = "none"            # none | silu_and_mul | gelu

class VocabEmbeddingLayer(LayerSpec):   # embedding 表（可列切）
    weight: WeightSpec                  # vocab × hidden

class ParallelLmLayer(LayerSpec):       # lm_head → 专用对象（Parallel LM head）
    weight: WeightSpec                  # vocab × hidden，column 切（out_per_card=vocab/tp）

class NormLayer(LayerSpec):
    hidden: int
    eps: float = 1e-6
    affine: bool = True

class RopeLayer(LayerSpec):
    head_dim: int
    rotary_dim: int | None = None
    theta: float = 10000.0

class AttentionLayer(LayerSpec):        # fused SDPA / MLA / sparse / sliding
    impl: str = "sdpa"                  # sdpa | mla | sparse_attn | sliding | compressed_*
    num_heads: int
    num_kv_heads: int
    head_dim: int
    mla_attrs: dict = field(default_factory=dict)     # q/kv lora、nope/rope、v_head_dim …

class MixtureOfExpertsLayer(LayerSpec): # FusedMoE
    num_experts: int
    num_experts_per_tok: int
    shared_experts: int = 0
    intermediate: int
    weight: WeightSpec                  # 专家权重（fused gate/act/down 一体）
    fused: bool = True
```

**装配 API（显式，无自动归类魔法）**
```python
DecodeLayerSpec.add(layer: LayerSpec) -> None        # 追加到 sub_layers
ModelSpec.add_embed(layers: list[LayerSpec]) -> None
ModelSpec.add_lm_head(layers: list[LayerSpec]) -> None
ModelSpec.add_decode_layer(layer: DecodeLayerSpec) -> None   # 追加到 decode_layers
ModelSpec.operators / DecodeLayerSpec.operators       # 只读顶序展平
Graph.tensors -> self.spec.tensors                    # 属性转发
```

**删除的旧路径（不复用兼容）**
- ❌ `Graph.add_operator(op)`（含按 `op.layer` 自动归类）
- ❌ `Graph.operators` 可变字段（读取统一走 `graph.spec.operators`）
- ❌ `spec_from_ops`、`flatten_spec`（`ModelSpec.operators` 顶序属性替代）
- ❌ `graph/spec.py` 模块
- ❌ 旧的裸 `up_proj`/`gate_proj`/`attn_*` 五子算子（融合见 2.2）

**调用点重写**（统一改用法，不写兼容层）：
- `graph/dump.py`：`graph_to_dict`/`write_spec`/`dump_dot` 经 `graph.spec`（`spec.operators`、`spec.tensors`）
- `graph/infershape.py`：遍历 `spec.operators`（Part 2 registry 化）
- `graph/builder.py`、各 `profile.build_graph`：装配 ModelSpec（embed/decode_layers/lm_head 均为语义层原语 / DecodeLayerSpec）
- `cli/main.py`：`analyze`/`infershape`/`gen-spec` 与 graph 交互处同步

`build_graph(meta, *, tp_size=1, expand=False) -> Graph`：装配 ModelSpec（embed 段、body decode_layers（展开=每层一个 `DecodeLayerSpec`；折叠=单个 layer0 模板 DecodeLayerSpec，`num_layers=L`）、lm_head 段）；返回 `Graph(meta, spec, tp_size, expanded, ...)`；不再有平面 operators 列表。

### 2.2 算子融合（vLLM 内核粒度，作用于语义层展开）

**Attention（稠密）**——`attn_reshape/attn_score/attn_softmax/attn_v/attn_concat` 合并为单个 fused SDPA 算子：
```
QKV LinearLayer ─▶ RopeLayer ─▶(reshape 并入)AttentionLayer(sdpa)[q,k,v]→ctx ─▶ O LinearLayer
```
- AttentionLayer(impl="sdpa") 的 `op_specs()` 产出单算子 `attn`：inputs `[q,k,v]`，outputs `[ctx]`，attrs `{head_dim, tp:"kv_heads", num_heads_per_card, num_kv_heads_per_card}`；输出 `[batch, seq, num_heads_per_card*head_dim]`
- 保留：`qkv_proj`(_组 Linear)、`rotary`(RopeLayer)、`o_proj`；其余子算子删除

**MLP（稠密 SwiGLU）**——`gate_proj`+`up_proj` 合并为单个融合权重：
```
[LinearLayer]gate_up_proj ─▶ [LinearLayer? 语义] silu_mul(内核算子) ─▶ down_proj(LinearLayer)
```
- `LinearLayer(name="gate_up", activation="silu_and_mul")`：weight dims `[2*i, h]`，`ParallelSpec(mode="column", out_per_card=2*i/tp)`；其 `op_specs()` 产出 `gate_up_proj`（inputs `[x_post]`，outputs `[up_gate]`）+ `silu_mul`（`silu_and_mul` kernel，inputs `[up_gate]`，outputs `[act]`，shape `[batch,seq,out_per_card/2]`）
- `down_proj` 保留为独立 LinearLayer（row 切）

**MoE（FusedMoE 粒度）**
- 一个 `MixtureOfExpertsLayer`；其 `op_specs()` 产出 `moe_router`（+`hash_moe_router` 变体）与 `moe_experts`（fused：gate_up+act+down 一体，无单独 down_proj），再到 `residual_add`
- `moe_experts` 输出 shape 改为 `[batch, seq, hidden]`（原 `mi/tp` 再 down）；`moe_router` attrs 增 `num_experts_per_card`

**影响点**：infershape、builder、profile、`_guess_layer_type`（识别 `attn`/`gate_up_proj`）同步更新。

### 2.3 op → 语义层映射表

| 现有 op | 语义层原语 | ParallelSpec |
|---|---|---|
| `embedding` | `VocabEmbeddingLayer` | row/column 可选 |
| `lm_head` | `ParallelLmLayer` | column, out_per_card=vocab/tp |
| `qkv_proj` | `LinearLayer` | column（heads 维度） |
| `o_proj`/`down_proj`/`mla_o_proj`/`o_b`/`mtp_proj` | `LinearLayer` | row |
| `mla_q_a`/`mla_kv_a`/`indexer_q`/`indexer_k`/`grouped_o_a` | `LinearLayer` | none/column |
| `mla_q_b`/`mla_kv_b` | `LinearLayer` | column（heads 切） |
| `gate_up_proj`（新） | `LinearLayer`（activation=silu_and_mul） | column, 2×intermediate |
| `rmsnorm`(norm_pre/norm_final) | `NormLayer` | none |
| `rotary` | `RopeLayer` | none |
| `attn`(新)/`attn_mla`/`sparse_attn`/`attn`(V4-sliding)/compressor/indexer_score/topk/hc_* | `AttentionLayer`(impl 细分) | kv_heads |
| `moe_router`/`moe_experts`/`hash_moe_router` | `MixtureOfExpertsLayer` | experts |

## 3. Part 2：注册中心 + 全算子 infershape 校准

### 3.1 `graph/registry.py`（新模块，独立注册管理）——结构同 v1

`OpRegistry`（op_type → `OpMeta{op_type, in_arity, out_arity, default_dtype, infer 规则, params_hook?, flops_hook?}`）+ `register_op` 入口；`LayerRegistry`（layer_type → builder(meta, tp_size, expand, li) → 组装语义 LayerSpec / DecodeLayerSpec 的函数）+ `register_layer`；`ModelRegistry`（architecture/family → ArchProfile）+ `register_model`。

- OpRegistry `default_dtype` 同时是 Part 3 dtype 的默认来源。
- `infer_shapes(spec, *, batch=1, seq=512)`：遍历 `spec.operators`，逐 op 查 OpMeta，校验 arity，调 `infer`；未注册 → error。
- `run_validation`（qkv/mla 维度一致性）保留。
- **迁移**：infershape 的 `_EXPECTED_INPUTS` + 巨型 `_apply` if/elif 全部改注册表驱动；现网全部 op_type（含新 `attn`/`gate_up_proj`）逐一注册。
- LayerRegistry：`profile.build_ops` 经其组装各 layer_type（dense/mla/moe/hash_moe/sliding_attention/compressed_sparse_attention/heavily_compressed_attention）。
- ModelRegistry：`profiles/__init__` 的 `get_profile`/`profile_for` 改注册表驱动（V3/V32/V4/R1/R1-Flash/Generic），签名返回不变。
- **校准（需求 14a）**：补齐/校准 MoE 算子与全 op 的 infershape；**回归测试**：DeepSeek V3/V32/V4（含 `--expand` 全部 layer_types/mlp）`infer_shapes` → 0 error / 0 warn。

## 4. Part 3：逐 weight 混合 dtype 权重

### 4.1 dtype 来源（载体：`WeightSpec.dtype`）

- `QuantSpec` 新增 `layer_dtypes: dict[str, str] = field(default_factory=dict)`，由 `quantization_config.layer_dtypes` 解析（如 `{attention: bf16, experts: fp8_e4m3, embed: bf16, lm_head: fp16}`）。
- 每个 `WeightSpec.dtype` 的决策顺序（`fixed` 组件恒用自身）：
  1. config `layer_dtypes.get(权重组/层类型, ...)`
  2. 所属层在 OpRegistry/LayerRegistry 的 `default_dtype`（专家专家默认 quant 方法 / `expert_dtype`）
  3. 回退 `quant.method`
  - 兼容：`expert_dtype` → `experts` 键默认；embed/lm_head/router 默认 bf16 固定。
- dtype 生效于 `WeightSpec.bytes = flat_params × DTYPE_BYTES[dtype] + 量化 scale`（沿用 `bytes_for` 对 fp8/int 的 block scale 逻辑）。

### 4.2 权重统计单一来源

- `profile.count / WeightStats` 的 `WeightComponent` 改为**从各语义层原语的 `WeightSpec` 汇总生成**（embed/lm_head/attention 各 Linear/Attention/VocabEmbedding/ParallelLm/MoE 的 weight），消除双份维护；`WeightComponent` 记录解析后 dtype。
- `expert_share`/`bytes_with_quant` 字节计算：组件有显式 dtype（fixed 或已按 4.1 解析）时用自身；否则用传入全局 quant。逐 weight dtype 为唯一权威。
- `memory`/`compute` 主链路按 `WeightStats.bytes`/active params 消费，不感知 dtype，**零改动**；`model.json`/spec 增加 per-layer dtype 快照。
- 新测试：`layer_dtypes={attention:bf16, experts:fp8_e4m3, embed:bf16}` 混合总字节与分量正确；默认（无 layer_dtypes）与现状一致。

## 5. CLI / 报告 / dump 集成

- `infershape`/`analyze`/`gen-spec` 全部走 `graph.spec`。
- `model.json` 层级：`embed（LayerSpec 摘要）/ decode_layers（LayerSpec 摘要）/ lm_head`，含 per-layer weight dtype。
- 文本报告 `[weights]` 可加 mixed-dtype 摘要行（不破坏现有段）。

## 6. 测试与验证

- 基准：现有 **157 测试全绿**（回归不降级）。
- 新增：
  - `tests/test_ir_assembly.py`：Graph→ModelSpec→DecodeLayerSpec→LayerSpec→OperatorSpec 装配、add_* API、顶序、`Operator` 别名、`lm_head`→ParallelLmLayer
  - `tests/test_layers_spec.py`：各语义层原语 weight/parspec/op_specs 展开
  - `tests/test_fused_ops.py`：`attn`/`gate_up_proj`/`silu_mul`(arity=1)/FusedMoE 的 infershape 与 op 集
  - `tests/test_registry.py`：Op/Layer/Model 注册/查找/deregister/未注册报错
  - `tests/test_infershape_moe_all.py`：V3/V32/V4 expand 全 layer_types + 全 op → 0 error/0 warn
  - `tests/test_mixed_dtype_weights.py`：混合 dtype 字节 + 默认回退
- CLI smoke：`analyze`（v3 混合 layer_dtypes / 默认）、`infershape`、`gen-spec` 均 exit 0。

## 7. 范围外

- 不改 memory/compute 的通信/吞吐/FLOPs 语义（Part 3 只换权重 dtype 字节）。
- 不做真实 kernel 执行/仿真；不引入 torch 依赖到 graph 路径。
- `Graph.add_operator`/`spec_from_ops`/`spec.py`/裸 `up_proj`/`gate_proj`/attn 五子算子均明确删除，无兼容保留。
