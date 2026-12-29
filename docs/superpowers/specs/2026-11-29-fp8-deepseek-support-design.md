# llmsim：FP8 混合精度权重统计与 DeepSeek 非标准架构支持 — 设计文档

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

日期：2026-11-29
状态：设计中（用户已确认第 1–3 节及逐项精算口径）

## 1. 背景与目标

现有 llmsim 的 `ModelMeta` 只从 `config.json` 提取通用 transformer 超参；
`estimate_num_params` / `estimate_active_params` 把 FFN 统一按 `3·h·intermediate` 计算；
`build_graph` 硬编码 QKV/up/gate/down 拓扑；`compute_memory` 用单一 `fw.quant`
字节数乘 `n_params`。因此：

1. FP8 检查点的实际权重大小（混合精度保留模块 + block scale + FP4 专家）无法表达；
2. DeepSeek V3/R1（MLA + DeepSeekMoE + MTP）、V3.2（DSA indexer）、
   V4（CSA/HCA compressor + mHC + hash-MoE + FP4 专家）的参数统计与图结构均不正确。

本需求交付：按组件精算的权重/激活参数统计、混合精度字节模型、
三族 DeepSeek 架构的算子级图构建与 infershape，并贯通显存/计算/报告/CLI。

已确认决策：

- 完整实现（代码 + 测试 + 示例 + 文档）。
- 架构细节以官方 HuggingFace config / modeling 源码 / 技术报告为准（联网核实）。
- FP8 统计按组件混合精度精算，计入 block scale 开销。
- 参数口径对齐官方：总参数含 MTP、激活参数默认不含 embedding，报告同时给双口径。
- 图构建做到完整算子级，含 shape 推导与校验。
- V4 compressor（CSA/HCA/indexer 内部 compressor）纳入统计与图构建。

## 2. 架构与模块边界

采用按 `model_type` 注册的架构 Profile 注册表，旧模型走 default profile 保证零回归。

```
src/llmsim/model/
  metadata.py        ModelMeta 增加 arch_family / quant / weight_stats 字段
  quant.py           NEW: QuantSpec + 混合精度字节与 scale 开销计算
  profiles/
    __init__.py      NEW: get_profile(model_type) 注册表
    base.py          NEW: ArchProfile 协议
    generic.py       NEW: 现有 dense/MoE 公式与图模板搬迁（行为不变）
    deepseek.py      NEW: DeepSeekBase + V3 / V32 / V4 子类
```

`ArchProfile` 接口：

- `extract(config) -> dict`：补齐架构专用字段；
- `count_params(meta) -> WeightStats`：分组件参数量、dtype、字节、激活量；
- `active_params(meta, include_embed: bool) -> int`；
- `kv_bytes_per_token(meta, dt, tp, pp) -> float`；
- `attention_flops(meta, tokens, num_requests, calib, tp) -> float`；
- `build_ops(meta, tp_size, expand) -> list[Operator]`；
- `infer_rules() -> dict[str, callable]` 与 `validate(graph) -> list[ValidationIssue]`。

`build_graph` / `infer_shapes` / `compute_memory` / `compute_estimate` 全部委托
`meta.profile`；未知 model_type 回退 generic 并在 IR 元数据标注 `certainty="inferred"`。

`WeightStats` 数据结构：

```python
@dataclass
class WeightComponent:
    name: str                 # embed / mla / dense_ffn / routed_experts / compressor_csa / ...
    params: int
    dtype: str                # 有效 dtype（bf16 / fp8 / fp4 / fp32）
    bytes: float              # 含 scale 开销的字节数
    active_params: int        # 单 token 激活量
    fixed_dtype: bool = False # 是否不随 fw.quant 覆盖而改变

@dataclass
class WeightStats:
    components: list[WeightComponent]
    total_params: int         # 含 MTP
    main_params: int          # 不含 MTP
    total_bytes: float
    scale_overhead_bytes: float
    active_incl_embed: int
    active_excl_embed: int
```

## 3. 量化与权重统计

### 3.1 QuantSpec

从 `quantization_config` 读 `quant_method` / `fmt` / `weight_block_size` /
`scale_fmt` / `modules_to_not_convert` / `ignored_layers`，从顶层读 `expert_dtype`。

- 组件字节：`params × DTYPE_BYTES[dtype] + ceil(params/(b0×b1)) × scale_bytes`；
  block 尺寸按每个 2D 权重矩阵近似（文档标注近似来源）。
- `scale_fmt`：`ue8m0 → 1B`，`float → 4B`；MXFP4 专家 `0.5 + 1/32 B/param`。
- `fixed_dtype` 组件（不随部署 quant 覆盖改变）：embed、lm_head、norm、
  MoE gate、indexer、V4 compressor 的 `kv_proj/gate_proj`（bf16）与
  `position_bias/ape`（fp32）。
- `weight_bytes_with_override(stats, quant)`：只覆盖非 fixed 组件的 dtype 字节，
  用于用户显式指定 `framework.quant` 重新估算部署体积。
- CLI 未显式给 `framework.quant` 时，以检查点自身 `meta.dtype` 为有效 quant
  （parser 记录 `quant_explicit` 标志），避免 FP8 检查点被当作 bf16 计算。

### 3.2 DeepSeek V3 / R1（`deepseek_v3`）

单层（忽略 bias 之外的项，bias 按官方实现计入）：

- `q_a = h·q_lora_rank`
- `q_b = q_lora_rank·n_h·(qk_nope_head_dim + qk_rope_head_dim)`
- `kv_a = h·(kv_lora_rank + qk_rope_head_dim)`
- `kv_b = kv_lora_rank·n_h·(qk_nope_head_dim + v_head_dim)`
- `o = h·n_h·v_head_dim`
- norm = `2h + q_lora_rank + kv_lora_rank`
- 前 `first_k_dense_replace` 层：`3·h·intermediate_size`
- 其余层：`router = h·n_routed_experts (+ n_routed_experts bias)`，
  `experts = (n_routed_experts + n_shared_experts)·3·h·moe_intermediate_size`
- 激活：dense 层全量；MoE 层只计 `(topk + n_shared_experts)·3·h·moe_intermediate_size`
- MTP 每层：完整 MoE 层 + `h·2h` 投影 + 2 个 norm；embedding/output head 与主模型共享
- embed / lm_head 各 `vocab_size·h`（`tie_word_embeddings=true` 时只计一次）

### 3.3 DeepSeek V3.2（`deepseek_v32`）

继承 V3 全部组件，每层新增 DSA indexer（bf16 保留、不量化）：

- `wq_b = q_lora_rank·(index_n_heads·index_head_dim)`
- `weights_proj = h·index_n_heads`
- 自带 compressor：`wkv/wgate = h·index_head_dim`，`ape = 4·index_head_dim`，`norm = index_head_dim`

KV cache 每 token 额外 `index_head_dim` entries（单头）。

### 3.4 DeepSeek V4（`deepseek_v4`）

单层 attention（按官方 `inference/model.py`）：

- `wq_a = h·q_lora_rank`，`wq_b = q_lora_rank·(n_h·head_dim)`
- `wkv = h·head_dim`（共享 KV，单头），`kv_norm = head_dim`
- `wo_a = (n_h·head_dim/o_groups)·(o_groups·o_lora_rank)`
- `wo_b = (o_groups·o_lora_rank)·h`，`attn_sink = n_h`
- mHC 每子层：`fn = (2+H)·H·(H·h)`，`base = (2+H)·H`，`scale = 3`；
  全局 `hc_head`：`hc_fn = H·(H·h)`，`hc_base = H`，`hc_scale = 1`

Compressor（按 `layer_types` 逐层选择）：

- `sliding_attention`：无 compressor
- `compressed_sparse_attention`（ratio=4, overlap coff=2）：
  `kv_proj = gate_proj = h·2·head_dim`，`position_bias = 4·2·head_dim`（fp32），
  `kv_norm = head_dim`；另含 Lightning Indexer：
  `wq_b = q_lora_rank·(index_n_heads·index_head_dim)`，
  `weights_proj = h·index_n_heads`，
  内部 compressor `wkv/wgate = h·2·index_head_dim`，
  `ape = 4·2·index_head_dim`，`norm = index_head_dim`
- `heavily_compressed_attention`（ratio=128, coff=1）：
  `kv_proj = gate_proj = h·head_dim`，`position_bias = 128·head_dim`（fp32），
  `kv_norm = head_dim`

MoE：全层 MoE，`n_routed_experts=384`、`topk=6`、`moe_intermediate_size=3072`；
前 3 层 `hash_moe`（静态 tid→eid，参数量同常规 MoE）；SwiGLU clamp 只影响计算不影响参数量。

默认调度（config 缺失时）：前 2 层 sliding，其后 CSA/HCA 交替；
`mlp_layer_types` 前 3 层 hash_moe，其余 moe。

### 3.5 校准目标（按官方标称四舍五入判定）

- V3/R1：主干 `671.0±0.5B`，含 MTP 总 `≈682.6B`（官方标注 685B），
  激活 `36.6±0.2B`（不含 embedding）/ `37.6±0.2B`（含 embedding）
- V4-Pro：`1.6±0.05T` 总 / `49±1B` 激活
- V4-Flash：`284±3B` 总 / `13±0.5B` 激活

## 4. 图构建与 infershape

- compact 模式：单层代表 + `layer_types` / `mlp_layer_types` 调度属性 + `num_layers`；
  `--expand` 生成逐层算子。
- 新增 op_type：
  - MLA：`mla_q_a`、`mla_q_b`、`mla_kv_a`、`mla_kv_b`、`mla_latent_norm`、
    `mla_o_proj`、`attn_mla`
  - MoE：`dense_ffn`、`hash_moe_router`；现有 `moe_router` / `moe_experts` 复用
  - MTP：`mtp_proj`、`mtp_block`
  - indexer：`indexer_q`、`indexer_k`、`indexer_score`、`indexer_topk`
  - V4：`compressor_csa`、`compressor_hca`、`sparse_attn`、`grouped_o_a`、`o_b`、`attn_sink`
  - mHC：`hc_collapse`、`hc_expand`、`hc_combine`、`hyper_head`
- infershape 关键规则：
  - `mla_q_a→[B,S,q_lora]`，`mla_kv_b→K[B,S,n_h/TP·qk_nope], V[B,S,n_h/TP·v_dim]`
  - `compressor_*→[B,S//ratio,head_dim]`（CSA 中间态 `2·head_dim`）
  - `indexer_topk→[B,S,index_topk]`
  - `hc_collapse→[B,S,h]`，`hc_expand→[B,S,hc_mult,h]`
  - `sparse_attn→[B,S,n_h/TP·head_dim]`
- 校验规则按架构替换：MLA 不再使用 `heads+2kvheads` 检查，改为 MLA latent 维度一致性检查。

## 5. 显存、计算与报告集成

- `compute_memory`：权重改用 `weight_bytes_with_override(meta.weight_stats, fw.quant) / tp / pp`；
  KV cache 委托 `profile.kv_bytes_per_token`：
  - generic 保持现有公式
  - V3/V3.2 用 `(kv_lora_rank + qk_rope_head_dim)·layers` 的压缩 latent，
    V3.2 另加 `index_head_dim·layers`
  - V4 用摊销模型：每层 `head_dim + head_dim/ratio`（有 compressor 时）
    `+ index_head_dim/ratio`（CSA indexer），乘 `DTYPE_BYTES[dt]`
- `compute_estimate`：`estimate_active_params` 委托 profile 的双口径；
  注意力 FLOPs 委托 `profile.attention_flops`，V3.2/V4 按稀疏/压缩比例缩减
  （近似建模，calib 中保留 `attention_coef` 作为回归系数）。
- 文本报告新增 `[weights]` 段：组件表（name/params/dtype/bytes）、
  `total/main`、`active_excl_embed/active_incl_embed`、`scale_overhead`；
  `report.yaml/json` 的 `model` 下增加 `weights` 字段。
- CLI 不新增子命令；`analyze` / `infershape` 自动识别新架构。

## 6. 测试与验证

- `tests/test_quant.py`：dtype 字节、block scale、ue8m0/float、FP4 expert、fixed_dtype 覆盖。
- `tests/test_profiles.py`：三族配置解析与组件求和、校准目标断言、双口径断言。
- 扩展 `test_metadata.py` / `test_builder.py` / `test_infershape.py`：
  官方 config fixture 下 op_type 存在性、expand 逐层数量、shape 校验零 error。
- 扩展 `test_memory.py` / `test_compute.py`：FP8 权重体积、V3/V4 KV cache 公式、quant 覆盖。
- `examples/models/` 增加三族最小 `config.json` fixture；
  `examples/analyze_deepseek_v3.yaml` / `analyze_deepseek_v4.yaml`。
- README 增加第 10 项需求映射、FP8/DeepSeek 支持说明与统计口径说明。

## 7. 范围外

- 不下载/解析真实 safetensors 权重（保持 config-only 策略）；权重大小为公式估算。
- 不实现 torch trace 对新架构的交叉验证（`--trace` 仍只覆盖 generic）。
- V4.1 多模态架构不在本轮范围。
