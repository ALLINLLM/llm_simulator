# llmsim：R1 显式支持 / FP8 精修 / 激活统计细化 与 三层 IR + 多维并行重构 — 设计文档

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

日期：2026-11-30
状态：设计中(用户已确认需求 10 四个扩展点、需求 11 三层 IR、PCP/DCP 语义、并行语义矩阵、配置对象定位)

## 1. 背景与目标

`2026-11-29-fp8-deepseek-support-design.md` 已交付 FP8/DeepSeek V3/V3.2/V4 的权重与图支持。
本设计在其基础上完成两条新需求：

- **需求 10（扩展）**：DeepSeek R1 系列显式识别、激活参数统计按组件细化、
  FP8 权重大小精修（e4m3/e5m2、mxfp8 block、excluded/fixed 口径）、
  R1 推理 token（think/answer）对 FLOPs/TTFT 的建模。
- **需求 11（重构）**：参考 vLLM / sglang 把模型拆成三层（模型层 / layer 层 / 算子层），
  引入一等配置对象（并行 / 硬件 / 采样），并行维度在 TP/PP 基础上新增
  SP、CP（DCP 切 KV、PCP 切 query 块）、DP，并贯通显存 / 计算 / 部署命令 / 报告。

已确认决策：

- 需求 10 与需求 11 均完整实现（代码 + 测试 + 示例 + 文档）。
- 需求 11 采用三层 IR 重构（ModelSpec → LayerSpec → Operator），扁平 Graph 兼容导出。
- 并行语义矩阵（下表）确认按此建模；PCP = 切 prefill query 块、DCP = 切 KV/cached context。
- 硬件配置重组为一等 `HardwareConfig`（GPU 规格 + CPU 开销 + 互联带宽 + 拓扑）。
- 采样配置承担结构化建模 + 推理 token 长度控制（beam 的 KV 多路、system/reasoning/answer 分段）。
- 按 vLLM 实现：SP 并入 TP（`sp_size == tp_size`，序列并行随 TP 使能，不独立成维）；
  DP 为模型副本（每副本权重/KV/FLOPs 不变，总卡数 ×dp）。
  模型并行 world = `tp × pp × cp`；总卡数 = `dp × world`。
- MoE 专家并行 EP 覆盖整个 world：开启时 `ep_size == world_size`（专家权重/FLOPs 按
  全部 rank 切分），并校验 `tp%ep==0`（TP 为主时）与 `n_routed_experts%ep==0`（略有交叠时以 world 约束为准）。

## 2. 并行语义矩阵（建模基准）

| 维度 | 权重/卡 | KV/卡 | FLOPs/卡 | 时延影响 |
|---|---|---|---|---|
| TP 含 SP（sp==tp）| ÷tp | ÷tp | ÷tp(线性层) | 通信随 tp 增；SP 使单卡激活显存 ÷tp |
| PP | ÷pp | ÷pp | 不变(各 stage) | +流水线 bubble |
| DP | 不变(副本) | 不变(副本内) | 不变 | 吞吐×dp，每副本 requests÷dp |
| CP/DCP | 不变(除 attn 相关) | ÷cp | ÷cp(attn) | +跨卡 KV 通信 |
| PCP | 不变 | 不变 | prefill÷pcp | prefill 时延÷pcp |
| MoE-EP | 专家÷ep(其余÷tp) | 不变 | 专家÷ep(其余÷tp) | +token dispatch all-to-all |

约束：`sp_size == tp_size`（不参与 world 乘积）；`world_size = tp*pp*cp`；`总卡数 = dp * world_size`；
EP 开启时 `ep_size == world_size`，且（TP 场景）`tp%ep==0`、一般场景 `n_routed_experts%ep==0`。

注：DCP 的 attention 裁减同时覆盖普通 attention 与 V3.2/V4 的 indexer / 稀疏 / 压缩注意；
PCP 只作用于 prefill 阶段的 query 分块并行，decode 不适用。

## 3. 需求 10：R1 / FP8 精修 / 激活统计 / 推理 token

### 3.1 DeepSeek R1 系列显式支持

R1 / R1-Flash / R1-Distill 与 V3 同构（MLA + DeepSeekMoE + MTP），无需新参数公式，但需显式路由：

- `model/profiles/__init__.py`：识别 `model_type ∈ {deepseek_r1, deepseek_r1_flash, ...}`
  及架构名 `deepseekr1*`，路由到 `V3Profile`（`family="deepseek_v3"`）。
- `ModelMeta` 新增 `reasoning_config`（enabled / reasoning_type），`metadata._EXTRA_INT_KEYS` 不动。
- report / JSON 展示 reasoning 类型；示例新增 `examples/analyze_deepseek_r1.yaml`（本地 mock config）。

### 3.2 激活参数统计细化

- `WeightStats.components[i].active_params` 已存在；新增聚合视图：
  - `active_components: list[{name, params, active_params, frac}]`（单 token 激活占比）；
  - `active_breakdown: dict[name->{active_layers, per_layer_active}]`。
- `WeightStats.build` 返回前计算上述字段；`report.yaml/json` 的 `model.weights` 下新增
  `active_components`；文本报告新增 `[activation]` 段展示每组件激活量与占比。
- DeepSeek 各组件已提供 `active_params`，只需透出；generic 同步补齐（dense 全激活、MoE topK+shared）。

### 3.3 FP8 权重大小精修（`quant.py`）

- 新增 dtype：`fp8_e4m3` / `fp8_e5m2`（均 1 字节）；`QuantSpec.from_config` 从
  `quantization_config.fp8_exp_type`（`e4m3`/`e5m2`）解析，缺省回退 `fmt`/`activation_scheme`，
  无法区分时统一记 `fp8`（默认 e4m3 字节口径）。
- `mxfp8`：`scale_fmt=ue8m0` 时每 `block[0]×block[1]` 个元素 1 字节 scale（现有逻辑精修）；
  `block` 缺省按 32 元素（MX 规范近似）。
- 校验 `weight_block_size` 两维为正整数；非法回退无 block。
- `fixed_dtype` 组件（embed / lm_head / norm / MoE gate / indexer / V4 compressor bf16 保留项）
  在 `bytes_with_quant` 覆盖时不改变字节（已部分实现，补单元测试）。
- MXFP4 专家 `0.5 + 1/32 B/param`（现有）与 V4 fp4 expert 路径保持对齐；补 block 覆盖测试。

### 3.4 R1 推理 token 建模

- 推理总长 = `system_tokens + reasoning_tokens(think) + answer_tokens`。
- `SamplingConfig`（见 4.2）承担 `system_tokens / reasoning_tokens / max_new_tokens`；
  `compute_estimate` 的 prefill 按 `input = system + think` 估算，
  decode/TPOT 按 `answer` 估算（report 分段展示 think / answer 时延）。
- reasoning 关闭时退化为现有 `input/output` 口径（零回归）。

## 4. 需求 11：三层 IR 与一等配置

### 4.1 三层 IR（`src/llmsim/graph/spec.py` 新建）

沿 vLLM（`models/* → DecoderLayer → layers/ops`）与 sglang（`models/ → layers/`）拆分风格：

- **算子层**：复用现有 `Operator`（`graph/ir.py`），op_type / inputs / outputs / attrs / tp。
- **layer 层**：`LayerSpec`：`name`、`depth`、`layer_type`（异构标签：
  `sliding_attention` / `compressed_sparse_attention` / `heavily_compressed_attention` /
  `hash_moe` / `moe` / `dense`）、`operators: list[Operator]`、`params`（该层参数与激活明细）。
- **模型层**：`ModelSpec`：`id`、`architecture`、`config_path`、`meta(ModelMeta)`、
  `embed`、`lm_head`、`layers: list[LayerSpec]`、配置引用（Parallel / Hardware / Sampling）、汇总参数。
- profiles 的 `build_ops` 演进为产出 `ModelSpec`；`build_graph` 消费 ModelSpec 并
  **展平为现有扁平 `Graph`**，dump / infershape / DOT 完全兼容。
- 新增分层 dump `model.json`（Model→Layer→Op 树），由 `dump` 模块新增 `dump_spec` 输出。

### 4.2 一等配置对象（`sim/config.py` 拆分）

```
ParallelConfig : tp_size, pp_size, dp_size, cp_size, ep_size,
                 cp_mode: none|dcp|pcp, world= tp*pp*cp, 总卡= dp*world
                 (sp_size 只读 == tp_size；ep 开启时 ep_size == world)
HardwareConfig : gpu(GPUSpec) + cpu(CpuOverheadSpec) +
                 interconnect_bw_gbps + topology(single|nvlink|ib | multi-node)
SamplingConfig : temperature, top_p, top_k, beam_width(→KV 多路倍数) ,
                 system_tokens, reasoning_tokens, max_new_tokens, early_stop
```

- `FrameworkConfig` 保留 framework / batch / chunked_prefill / spec_decode /
  prefix_caching / quant / max_model_len；`tp_size/pp_size` 迁移至 `ParallelConfig`
  （`FrameworkConfig` 暴露属性委托，避免破坏现有调用点）。
- `HardwareConfig` 替代 `SimConfig.backend_name + cpu` 的零散组装；GPU 目录、`--gpu-yaml`、
  `--cpu-yaml` 照旧；`interconnect_bw` 缺省取 `GPUSpec.interconnect_bw_gbps`。
- YAML 扩展：

  ```yaml
  framework:
    parallel: {tp: 8, pp: 1, dp: 1, cp: 1, cp_mode: none}
    sampling: {temperature: 0.6, system_tokens: 0, reasoning_tokens: 0, max_new_tokens: 256}
  hardware: {interconnect_bw_gbps: 900, topology: nvlink}
  ```
- `ParallelConfig.sp_size` 为只读属性，恒等于 `tp_size`（vLLM 将序列并行并入 TP）；
  `framework.parallel` 不接受独立 `sp_size` 维度。
- `ep_size`：默认 1（关闭）；>1 时校验 `ep_size == world_size`（EP 覆盖整个 world），
  并对 MoE 校验 `n_routed_experts % ep_size == 0`（在 engine 给出 warning 而非硬失败）。

### 4.3 显存与计算并行落地

- `memory.py`：`weights ÷ tp ÷ pp`；`KV ÷ tp ÷ pp (÷cp if dcp)`；DP 为副本不减单卡权重/KV、
  总卡 ×dp；PCP KV 不减；SP 使单卡激活显存 ÷tp（tp>1 时）；EP 开启时专家权重
  单独 `÷ep`（非专家仍 `÷tp÷pp`）；
  `cards_needed = max(dp*world_size, ceil(total_gb/vram))`。
- `compute.py`：
  - `_flops_prefill`：非专家 FLOPs `÷ tp`（SP 并入、不另除 sp），专家 FLOPs `÷ ep`
    （EP 开启时，否则并入 `÷tp`）；PCP 下再 `÷ pcp`；
    DP 下每副本处理 `num_requests/dp`；DCP 只减 attention（`attention_flops` 传入有效 cp）。
  - `decode`：TP 线性 FLOPs ÷tp、EP 专家 ÷ep、DCP 减 attention；DP 分摊 batch 且吞吐×dp；
    PCP 不参与 decode。
  - `_utilization`：cp 增加通信相关利用率折减（calibration.yaml 内 `parallel.` 段系数）。
- 新增通信开销估算（`sim/comm.py` 或并入 compute）：all-gather 量 =
  `seq×hidden×dtype / interconnect_bw`，与计算时延取 max/叠加（系数入 calibration）；
  仅对 DCP/PCP 计入独立跨卡通信（TP/SP 的 all-reduce 已由利用率折减覆盖）。
- `gen-deploy`：vLLM `--context-parallel-size`、`--data-parallel-size`（SP 并 tp）、
  `--expert-parallel-size`；sglang `--cp-size`、`--dp`、`--ep`（按两框架实际 flag 校准）；
  DP/PCP 结合现有 batch 参数。

## 5. CLI / 报告 / dump 集成

- `analyze` / `infershape` 解析新 `parallel` / `sampling` / `hardware` 段；
  `gen-deploy` 使用 `ParallelConfig.world_size` 推导总卡数提示。
- 文本报告新增 `[parallel]`（各维度、world_size、通信占比）与 `[sampling]`
  （system/think/answer 分段）段；`report.json/yaml` 同步 `model.weights.active_components`。
- `infershape --dump-spec`（或 analyze 默认）输出 `model.json` 分层结构。

## 6. 测试与验证

- `test_quant.py`：fp8_e4m3/e5m2、mxfp8 ue8m0 block、非法 block 回退、fixed_dtype 覆盖。
- `test_profiles_*`：R1 路由到 V3Profile、激活明细字段、R1 推理 token 分段 FLOPs。
- 新增 `test_spec.py`：三层 IR → 扁平 Graph 往返（算子数 / 连通性一致）、model.json dump。
- 新增 `test_parallel.py`：各维度（sp/dp/dcp/pcp/tp/pp）memory/FLOPs 单测 +
  `world_size` 乘积断言 + 组合场景。
- `test_deploy.py`：新 flag 快照（vllm/sglang）。
- 回归：既有 113 用例全部保持通过；README 更新需求映射（10/11）。

## 7. 范围外

- 不下载/解析真实 safetensors 权重（保持 config-only）。
- 不实现真实通信原语建模（仅估算通信量与时延占比）。
- 多节点拓扑只做带宽/拓扑枚举配置，不做真实 RDMA 建模。
- torch trace 对新架构/并行不扩展（`--trace` 仍只覆盖 generic）。
