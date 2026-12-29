# llmsim 需求与实施规范

> 本文是项目需求、架构约束和验收口径的维护记录，不是聊天记录，也不是单次性能报告。
> 当前使用入口： [项目首页](../index.md) · [功能文档](../feature/README.md) · [对外培训](../training/README.md) · [项目交接记录](claude-project-handoff.md) · [开发规范](development.md)

## 1. 文档用途与阅读规则

### 1.1 这份文档记录什么

- 记录项目从初始需求到当前实现的主要目标、设计约束和验收要求。
- 记录已经完成的需求、对应的实现归属和主要回归依据。
- 记录尚未完成或需要继续校准的工作，避免把历史计划误认为当前能力。
- 保留原始需求意图，但不重复记录临时聊天过程、单次命令输出或未经复核的性能数字。

### 1.2 发生冲突时的优先级

1. 当前工作树中的代码和测试；
2. [CLAUDE.md 开发规范](development.md)；
3. [项目交接记录](claude-project-handoff.md)中的当前版本说明；
4. 本文的需求和历史设计记录。

本文描述的是“要解决什么问题”，具体“现在如何使用”以[功能文档](../feature/README.md)和[培训材料](../training/README.md)为准。

## 2. 项目目标与边界

### 2.1 核心目标

llmsim 是一个静态大模型推理与部署模拟器。它读取模型 `config.json`、场景 YAML、硬件规格、并行策略和请求负载，估算模型部署方案的容量、工作量、通信、时延和吞吐。

项目需要支持：

- vLLM 与 SGLang 场景建模；
- Prefill、Decode 和 Chunked Prefill；
- Dense、MoE、MLA、稀疏注意力和非标准 Transformer 结构；
- TP、PP、DP、EP、SP、PCP、DCP 并行；
- FP8、FP4、INT8、INT4、BF16、FP16 及混合组件精度；
- GPU/NPU 设备目录、CPU 调度开销和互联带宽；
- `analyze`、`infershape`、`profile`、`search` 和 `gen-deploy` 工作流；
- 合部署与 Prefill/Decode 分离部署的自动候选搜索。

### 2.2 明确不属于项目的能力

- 不运行真实模型推理；
- 不下载模型权重；
- 不采集 GPU/NPU 硬件计数器；
- 不保证特定框架版本一定可以启动；
- 不提供线上排队、P99 或服务 SLA 保证；
- 不执行生成的部署脚本；
- 不把理论峰值、模拟时延或生成命令称为实机验证结果。

模型来源可以是本地目录、`config.json` 或 Hugging Face/ModelScope 仓库 ID。远端来源只读取模型配置，不下载权重。

## 3. 最高架构原则

> **Operator 独占算子语义，Layer 独占层和拓扑，Model 独占模型构建与统计，外部层只消费模型结果。**

### 3.1 Operator

Operator 负责：

- 输入输出 Shape 和 dtype；
- FLOPs 公式；
- HBM 访存字节；
- 通信链路字节；
- 路由命中、专家负载和 Scale 读取；
- 输出张量及运行时专家负载。

Profile、Report、Search 和 CLI 不得重新推导算子工作量或修改算子 Shape。

### 3.2 Layer

Layer 负责：

- 层内算子组合；
- 权重和 Scale 的持有；
- TP/EP/PP/SP/PCP/DCP 分片；
- 层间张量连接；
- 通信算子插入；
- PP、CP、SP 和布局变换。

### 3.3 Model

Model 负责：

- 模型结构构建；
- 架构路由和模型约束；
- `ExecutionContext` 阶段上下文；
- 图构建和阶段重建；
- 权重、工作量、容量和调用次数聚合。

### 3.4 外部模块

| 模块 | 允许职责 |
|---|---|
| `Graph` | 导出图结构，不重新构图 |
| `Worker` | 装配配置、模型、硬件和校准 |
| `Sim` | 调度、硬件校准应用、计时和流水线关键路径 |
| `Profile` | 展示模型工作量和计时结果，生成 Excel |
| `Search` | 枚举候选、资源预算、SLA 过滤和目标排序 |
| `CLI` | 参数解析和命令编排 |
| `Report` | 文本、JSON、YAML 展示 |

## 4. 需求清单与当前状态

状态说明：

- **已完成**：当前代码、测试和文档已经覆盖；
- **部分完成**：有实现，但仍有明确的精度或实机校准边界；
- **后续工作**：尚未作为当前能力承诺。

### 4.1 工程、图和模型基础（需求 1–19）

| 编号 | 需求 | 当前状态 |
|---:|---|---|
| 1 | 基于 vLLM/SGLang 进行模型部署建模，支持不同并发和 Chunked Prefill | 已完成 |
| 2 | 支持 910B、H20、H200、B200 等 GPU/NPU 后端及 CPU 调度开销 | 已完成，设备目录位于 `backends` |
| 3 | 支持本地模型、Hugging Face 和 ModelScope 配置解析，只读取 `config.json` | 已完成 |
| 4 | 形成可安装的 Python 项目并构建 wheel | 已完成 |
| 5 | 保留模型图结构，支持 Shape 推导、校验和图导出 | 已完成 |
| 6 | 修正 Graphviz 生产者到消费者的箭头方向 | 已完成 |
| 7 | 区分 Embedding、Residual 和层间 Tensor 名称，并支持折叠层显示 | 已完成 |
| 8 | 修复 Residual/MLP 输出错误汇聚到 Final Norm 的连接 | 已完成 |
| 9 | 展开多层时为中间 Tensor 保留层编号，形成真实串行结构 | 已完成 |
| 10 | 支持 FP8 权重、DeepSeek R1/V3.2/V4 等非标准结构 | 已完成，仍需真实环境校准 |
| 11 | 参考 vLLM/SGLang 拆分 Model、Layer、Operator、并行、硬件和采样配置 | 已完成 |
| 12 | 统一 `OperatorSpec`、`LayerSpec`、`ModelSpec` 与 Graph IR | 已完成 |
| 13 | 支持不同算子和组件的混合 dtype 权重 | 已完成 |
| 14 | 校准 MoE 与算子 Shape，建立 Model/Layer/Operator 注册管理 | 已完成 |
| 15 | 使用 `DecodeLayerSpec`、Linear、Norm、RoPE、Embedding 和 Parallel Layer | 已完成 |
| 16 | 将算子归类并统一 `infer_shapes`、`infer_flops`、`infer_memory` | 已完成 |
| 17 | 让层持有实际计算权重，并统一模型工作量与显存统计 | 已完成 |
| 18 | 清理冗余代码并整理项目结构 | 已完成 |
| 19 | 扩展 DeepSeek V3/V3.2/V4/V4.1、GLM5.2 等模型 | 已完成，通用模板不代表框架兼容声明 |

### 4.2 量化、权重、MoE 与并行（需求 20–33）

| 编号 | 需求 | 当前状态 |
|---:|---|---|
| 20 | FP8 Linear/MoE 在 Quant 和 QuantMatmul 前插入正确的数据路径 | 已完成 |
| 21 | 权重必须挂在计算 Layer 上，并由计算 Operator 消费 | 已完成，有架构回归守卫 |
| 22 | 修复 DeepSeek V3.2 重复 Tensor 边 | 已完成 |
| 23 | 按 V3.2/V4 实现校正 V4.1 与 GLM5.2 | 已完成 |
| 24 | 将 TP、PP、SP、CP、EP、DP 嵌入 Layer 到 Operator 的建模链路 | 已完成 |
| 25 | 量化 Scale 随 WeightSpec 管理，移除独立的 `add_scale_tensor` 入口 | 已完成 |
| 26 | 融合 Shared Expert 和 Router Expert 的权重与层模板 | 已完成 |
| 27 | MoE 先执行 TopK 路由，再进行专家计算 | 已完成 |
| 28 | 增加无图 `BaseArchProfile`，支持通用参数化评估 | 已完成 |
| 29 | 在 Layer 内插入 AllReduce、AllGather、Send、Receive、Dispatch、Combine、ReduceScatter | 已完成 |
| 30 | 建模 Chunked Prefill、PP 重叠、独立 Prefill/Decode 负载和部署搜索 | 已完成 |
| 31 | FP8 权重 Scale 的运行时 dtype 使用 FP32 | 已完成 |
| 32 | 区分 Excel 计费精度、张量 dtype 和累加精度 | 已完成 |
| 33 | 将 SP 从 Profile 移入模型 Layer | 已完成 |

### 4.3 需求 34–37：模型成为唯一语义来源

| 编号 | 目标 | 当前状态 |
|---:|---|---|
| 34 | CP 通信完整进入模型图，使用 `ExecutionContext`，统一 Attention/KV/Indexer Shape | 已完成 |
| 35 | Operator 独立定义数学计算、访存和通信语义，Profile 不再覆盖公式 | 已完成 |
| 36 | SP 激活容量根据实际布局计算，统一 PCP/DCP KV 切分 | 已完成 |
| 37 | Analyze、Profile、Search、Deploy 共用模型侧并行合法性校验 | 已完成 |

### 4.4 需求 38：模块粒度优化

已完成：

- `base_layer.py` 拆分为 Core、Linear、Attention、Embedding、MoE、Decoder；
- `deepseek_layers.py` 拆分为 MLA、Indexer、V4 Sparse、mHC、Endpoints 和 Weights；
- `search.py` 拆分为 Candidates、Constraints、Plans、Ranking、API；
- 权重统计归入 `model/statistics/weights.py`；
- 量化规格归入 `model/metadata/quant.py`。

### 4.5 需求 39–41：硬件归属与文档

| 编号 | 需求 | 当前状态 |
|---:|---|---|
| 39 | 硬件配置统一归入 `backends`，非硬件场景配置归入 `config` | 已完成 |
| 40 | 更新 README、专题文档、交接记录、硬件资料和示例配置 | 已完成 |
| 41 | 创建面向外部培训和推广的 `docs/training` 文档体系 | 已完成 |

硬件配置的当前入口：

```yaml
hardware:
  backend: h200
  topology: nvlink
  interconnect_bw_gbps: 900
  cpu:
    num_sched_cores: 8
    sched_cost_us_per_step: 50
    us_per_token_cpu: 1
```

并行配置的当前入口：

```yaml
framework:
  parallel:
    tp_size: 4
    pp_size: 1
    dp_size: 2
    pcp_size: 1
    dcp_size: 1
    enable_sp: true
```

旧的顶层 `backend`、`cpu`、`gpu_yaml`、`framework.tp_size`、`cp_size`、`cp_mode` 和输入型 `sp_size` 不再提供兼容解析，会直接报错。

## 5. 当前已知边界与后续工作

1. **真实框架差异**：vLLM/SGLang 的具体版本、Attention 后端和 CP 变体仍需固定上游版本后逐项核对。
2. **容量峰值**：当前 PP 权重按平均分摊，激活峰值仍是布局匹配后的比例模型，不是完整 Tensor 生命周期模拟。
3. **通信模型**：链路带宽和启动延迟是静态校准参数，尚未表达所有节点内外拓扑、拥塞和布局转换开销。
4. **性能校准**：Roofline 近似不能覆盖所有 Kernel 的形状敏感性、排队、连续批处理和计算通信重叠。
5. **PD 搜索**：当前搜索按候选空间、服务批次和共享 KV 链路估算，不直接预测线上 P99。
6. **模型扩展**：通用模板不是目标框架已经支持该模型的声明；新增模型需要配置、Shape、权重、Profile、搜索和回归测试。
7. **硬件扩展**：新增设备必须说明来源、单位、精度档位和是否为理论峰值，缺少能力时应明确报错。

## 6. 验收与维护规则

### 6.1 最小回归

```bash
export HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1
uv run --locked --extra dev pytest -q --tb=short
git diff --check
```

涉及 CLI、并行、Profile、搜索或文档时，还应执行：

```bash
uv run --extra docs mkdocs build --strict
```

### 6.2 修改行为时必须同步更新

- 所属层级的单元测试；
- `tests/test_model_execution.py` 的消费者一致性回归；
- 相关功能文档；
- [项目交接记录](claude-project-handoff.md)中的当前状态和验证结果；
- 如果是配置或 CLI 行为，至少更新一个可离线运行的示例。

### 6.3 结果表达规则

- 模拟时间必须标注为静态估算；
- 理论峰值不能写成实测吞吐；
- 显存超限的场景可以输出报告，但不能写成可部署结论；
- 生成的部署命令只作为模板，不能自动执行；
- 对比结果必须保存模型配置、场景 YAML、硬件目录、校准文件和原始输出；
- 不保存令牌、密钥、私有模型凭据或原始会话日志。

## 7. 文档体系

| 文档 | 用途 |
|---|---|
| [项目首页](../index.md) | 安装、入口和产品介绍 |
| [功能索引](../feature/README.md) | 模型、算子、Layer、并行、Profile、搜索和后端指南 |
| [培训课程](../training/README.md) | 面向外部受众的原理、实验和部署选型课程 |
| [项目交接记录](claude-project-handoff.md) | 当前架构、历史修正、复现命令和工作树验证 |
| [开发规范](development.md) | 根目录 `CLAUDE.md` 的站点化展示 |
| `docs/superpowers/` | 历史设计与实施计划，仅作背景参考 |
