# llmsim 项目理解与优化记录

**交接日期：2026-12-28 · CLI：llmsim 0.1.0 · 当时的 Git HEAD：`ae2bbe9`**

本记录面向后续维护者和接手的 Claude 会话。它说明项目为什么这样实现、哪些结论已被修正、如何复现实验，以及哪些工作尚未完成。它不是逐字会话备份，也不是实机性能报告。

**版本边界：各节结果来自对应日期的工作树，不是仅检出 `ae2bbe9` 的结果。** 当时有暂存、未暂存和未跟踪的代码共存，特别是 [Profile](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/profile)、[CP 布局](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/context.py)、[模型统计](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/statistics)、[流水线](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/pipeline.py)、[部署搜索](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/deploy/search) 以及两个基线 YAML。迁移到别处时核对这些文件和 [uv.lock](https://github.com/ALLINLLM/llm_simulator/blob/master/uv.lock)，不能只复制 Git 日志或一个补丁。

[使用入口](https://github.com/ALLINLLM/llm_simulator/blob/master/README.md) · [对外培训](../training/README.md) · [功能索引](../feature/README.md) · [工作指南](https://github.com/ALLINLLM/llm_simulator/blob/master/CLAUDE.md) · [复现实验](#reproduce) · [后续工作](#next) · [追加记录模板](#append)

## 1. 项目解决什么问题

输入是模型 `config.json`、推理场景 YAML、硬件规格和校准参数。输出回答四类问题：单卡能否容纳模型；Prefill 与 Decode 的主要成本是什么；增加卡数、改变并行或量化会怎样；在延迟与卡数约束下哪种部署值得上机验证。

- **可以做**：对相同负载比较方案，逐层审查张量、权重和通信，验证理论计算量、容量及调度假设，筛掉明显不可行的候选。
- **不能直接做**：执行真实推理、测量 GPU/NPU 利用率、保证特定框架版本能启动、给出线上排队或 P99 SLA。`gen-deploy` 生成命令模板，不启动服务，也不自动搭建 PD 调度与 KV 交换系统。
- **读结果的顺序**：先看 `issues` 和 `warnings`，再看 `memory.fits_single`，然后比较同口径的时间、工作量和热点。能生成报告不代表能装下模型；张量自洽不代表上游框架支持该组合。

## 2. 从配置追到一行 Excel

| 环节 | 代码入口 | 应在这里解决的问题 |
|---|---|---|
| 命令和装配 | [CLI](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/cli/main.py)、[SIMEngine](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/engine.py)、[SIMWorker](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/worker/worker.py) | 选择命令、校验配置、装配模型和后端、生成报告。`search` 直接调用搜索模块。 |
| 场景与模型来源 | [配置](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/config.py)、[解析器](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/resolver.py)、[元数据](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/parser.py) | 本地 → Hugging Face → ModelScope，只需配置文件。相对路径按运行目录解析。硬件和场景策略分开校准，各自按字段覆盖。 |
| 架构选择 | [路由](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/__init__.py)、[注册表](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/registry.py) | 按模型类型及架构匹配，专用规则在通用兜底之前。先确认走有图还是无图路径。 |
| 层、权重、算子 | [通用层](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/core.py)、[DeepSeek 层](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/layers/deepseek)、[ModelSpec](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/spec.py)、[算子](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/operators) | Layer 负责权重、分组和算子序列；算子负责 Shape、FLOPs、HBM 及必要的链路流量；模型规格汇总权重与层数。 |
| 图与阶段 | [PhaseModel](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/phase.py)、[Graph](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/ir.py)、[形状推导](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/inference.py)、[导出](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/graph/dump.py) | Worker 初始化时物化独立的 Prefill/Decode 阶段模型；`bind_step()` 只绑定动态 batch、序长和 KV，保留静态权重和阶段拓扑。`model.json` 和 `graph.json` 应有相同的算子顺序。 |
| 显存与执行 | [memory](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/memory.py)、[compute](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/compute.py)、[阶段计时](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/timing.py)、[分析](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/analysis.py) | 显存容量不等于单次 HBM 流量。有图优先使用阶段算子计时；无图采用解析估算。 |
| 调度、报表与推荐 | [pipeline](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/pipeline.py)、[report](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/profile/report.py)、[xlsx](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/profile/xlsx.py)、[search](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/deploy/search)、[generator](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/deploy/generator.py) | 流水线关键路径、两张工作表、整数部署枚举、命令映射。不要在写表时另造一套成本公式。 |

**定位异常示例**：如果 Excel 显示 O 投影过快，先找其输入 Shape 和被读取的权重、Scale，再找 `graph.json` 中的生产者和分组，确认 `num_layers`、分块重复次数、阶段和归约组。只有计算量和字节数都正确后才检查硬件峰值与校准。所有图模型均按首个 Prefill 批次的首块导出；后续块和 Decode 使用独立上下文。

## 3. 项目演进与已修正的问题

原始需求在 [skill_vibe.md](skill_vibe.md)，早期方案在 [设计稿](../superpowers/specs/) 和 [分阶段计划](../superpowers/plans/)。这些记录包含曾经使用的文件路径与方案；当前行为以实际代码和回归为准。下表按依赖关系整理，不把尚未提交的工作冒充为单独的 Git 提交。

| 阶段 | 原问题或需求 | 采取的做法及回归依据 |
|---|---|---|
| 需求 1–9：工程与图 | 需要离线安装、按配置建模，图中有箭头反向、层间张量同名、残差误连 | CLI、wheel 项目、配置解析、图导出。按生产者 → 消费者连线；折叠记录重复次数，展开为独立层名。见 [图导出测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_dump.py)、[去重测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_dot_dedup.py)。 |
| 需求 10–19：模型分层 | 把架构特例、逐算子推导和参数统计混在一起不易扩展 | `ModelSpec → DecodeLayerSpec → LayerSpec → OperatorSpec`。架构、层和算子按各自职责注册；GQA、MoE、MLA、稀疏和分组投影分开。见 [构建测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_builder.py)、[注册测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_registry.py)。 |
| 需求 20–29：权重与通信 | 统计专用假层与实际计算脱节，混合精度、专家激活量、切分和通信易重复计算 | 权重必须由计算层承载并被算子消费；量化 Scale 随权重走。共享与路由专家按模板融合；先路由再执行。增加无图 `BaseArchProfile`。见 [权重约束](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_weight_carrying_rule.py)、[专家测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_moe_layer.py)。 |
| 硬件与算力 | 稠密与稀疏、卡级与整机、Wave 与硬件单元计数容易混淆 | 拆分 AMD/NVIDIA 峰值函数，规格表允许显式覆盖，独立处理 FP4 档位。见 [峰值测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_gpu_peaks.py)、[架构报告](../devices/amd-nvidia-gpu-architecture-zh.html)。 |
| Profile 与热点 | 只有模型总时间，难以追到瓶颈；固定列号和集中式通信计费容易漂移 | 字典记录同时定义列名和值；算子实现 `infer_traffic()`。保留 PP 接收端本地耗时、端到端去重。按列名回读 Excel。见 [Profile 测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_profile.py)、[通信测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_comm_operators.py)。 |
| SP、PCP、DCP | 曾把不同并行都当作全局序长除数，漏掉缓存、索引器和采样通信 | SP 仅改符合条件的子序列；CP 依赖真实数据边界。分开当前 KV 写入、历史读取、Top-K、Q、LSE、输出校正和采样恢复。见第 5 节。 |
| 需求 30：分块、PP 与阶段负载 | 串行累加不能表示流水重叠；同一并发和输入长度不能表示独立 P/D 压测 | 商余分配 PP 层，逐块按实际累计 KV 计算阻塞式流水线；`infer.prefill`、`infer.decode` 独立解析。保留全部请求和首批两种 FLOPs 口径。见 [流水测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_pipeline.py)、[计算测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_compute.py)。 |
| 需求 30：部署搜索与 PD | 只按总卡数或四舍五入实例比，可能违反容量、延迟或网络约束 | 分别枚举部署、分离部署的整数实例及拓扑，保留五个目标和筛除原因；增加目标/实际实例比、卡数比、供需比及三侧容量利用率。见 [搜索测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_search.py)。 |
| 需求 31–32：FP8 与计费精度 | FP8 权重 Scale 错随权重使用 FP8，输出 dtype 被误当成硬件吞吐档位 | FP8 系运行时 Scale 统一 FP32，未知块形状不虚构维度；区分存储、计算档位与累加精度。见 [量化测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_quant.py)、[量化算子测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_quant_ops.py)。 |
| 最近一次 CP 复核 | 起初只改 Attention 头数，仍按物理 TP 切所有投影，进入 Attention 才缩短查询；未表示 SGLang FFN 行恢复 | 将分行提前到投影前，按 Attention TP 建实际权重、Scale、O 归约；加入 FFN/EP 边界及分组 O，取消 Profile 二次缩放。见 [MLA/V4 回归](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_deepseek_layers.py)、[阶段图回归](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_infershape.py)。 |

## 4. 模型、量化与硬件的计量约定

### 4.1 两条模型路径

- **图模型**：通用 dense/GQA、MoE、GLM-5 系模板、DeepSeek V3/R1、V3.2、V4/V4.1 等。V3 的压缩 KV 与多头 Q 分开，吸收 K/V 矩阵用 BMM；V3.2 增加独立索引器；V4 系按层使用滑窗、压缩缓存、分组 O 和多通道残差。`index_n_heads` 不是主 Q 头数。详见[模型指南](../feature/model/README.md)。
- **解析模型**：[BaseArchProfile](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/base.py) 用于当前 Kimi、Qwen3.8、Qwen4 等路由。可以估算参数、容量、时间和搜索，不伪造逐算子 Profile。全模型参数与每卡驻留量分开，`local_weight_bytes()` 按投影副本修正。通用参数公式不是专用架构的真实前向实现。
- **不要重复切分**：建图时权重维度会原地改变，不能拿已切过的对象重建另一拓扑。图模型报告保留切分前的全模型参数，显存取 TP/EP 本地权重后再按 PP 平均；DP 计入 `cards_needed`，只有相应扩大 EP 才会降低专家驻留量。MoE 容量按本卡常驻专家，FLOPs 按激活专家。前向未执行的 MTP 参数不能直接算入主路径激活量。

### 4.2 量化、显存、访存

- [量化规格](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/quant.py)区分 checkpoint 与运行时。FP8/E4M3/E5M2 GEMM 常见输入顺序为 `x_quant, x_scale, weight_quant, weight_scale`，对应 `fp8, fp32, fp8, fp32`；输出可为 BF16。二维块 Scale 为 `[ceil(N/b0), ceil(K/b1)]`，批量权重保留前导维。不要把 UE8M0 存档格式直接当成运行时 FP8 Scale，也不要把 FP8 规则套到 FP4。
- 单卡容量估算为权重（含 Scale）+ KV + 激活代理 + 碎片。GQA 每 Token KV 约 `2 × 层数/PP × max(1, KV头数/AttentionTP) × head_dim × 元素字节数`。MLA 主缓存按 `kv_lora_rank + qk_rope_head_dim`，另计索引、滑窗或压缩结构。
- KV 预留乘 `ceil(max_model_len / DCP) × max_num_seqs × beam_width`。PCP、SP 不直接除持久 KV。`traffic_gb` 表示访问量，不再加到容量。PP 平摊和激活系数不能代替最重 stage 的实测峰值。[显存详解](../feature/model/memory-quantization.md)

### 4.3 峰值和算子时间

[设备目录](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu_backends.yaml) 当前有 11 个预设：NVIDIA H20/H100/H200/B200/B300/Rubin，AMD MI300X/MI355X/MI450X/MI455X，Ascend 910B。统一比较单卡稠密峰值，1 MAC = 2 FLOPs，GB 为十进制。硬件目录显式参数优先于命名配置默认值。

```text
AMD WMMA TFLOPS = WGP数 × SIMD/WGP × (M×N×K / 发射间隔周期) × 2 × GHz / 1000
NVIDIA TFLOPS   = SM数 × TensorCore/SM × MAC/核心/周期 × 2 × GHz / 1000
HBM GB/s        = 堆栈数 × 每堆栈位宽 × 单引脚Gb/s / 8
```

[AMD 代码](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu/amd.py)中 `16×16×128` 是整条 Wave 级指令的 32,768 次 MAC，不再乘 Wave32 或未经证实的物理 Matrix Core 数。MI450 系列用 256 WGP、4 SIMD/WGP、2.4 GHz、FP4/FP8 间隔 4/8 周期，分别约 40,265/20,133 TFLOPS；间隔由峰值折算，不是实测延迟。前代 CU/MFMA 不照搬该公式。[NVIDIA 代码](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu/nvidia.py)中 H100 SXM 示例为 `132×4×512×2×1.83/1000 ≈ 989.43 TFLOPS`。910B 使用通用成本抽象，没有执行 CANN。

```text
计算 ms = FLOPs / (峰值 TFLOPS × 计算效率 × 10^9)
访存 ms = HBM 字节 / (显存 GB/s × 访存效率 × 10^6)
链路 ms = 启动 ms + 远端字节 / (互联 GB/s × 链路效率 × 10^6)  # 有传输时
单次算子 ms = max(计算 ms, 访存 ms, 链路 ms)
```

[设备标定](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/calibration.yaml) 与[场景策略](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/calibration.yaml)：矩阵 0.60、HBM 0.80、链路 0.75、链路启动 2 μs。矩阵按实际计算档位，向量采用 FP32 等效代理，缺少向量峰值时回退 BF16 峰值的 1/16；通信不使用矩阵档位。**计费精度不是张量列表，也不是累加器精度**。报表利用率是模型推导值，不是硬件计数器。

## 5. 并行规则：先确定每个 rank 持有什么

令 `T=tp_size`、`C=pcp_size`、`D=dcp_size`、`A=attention_tp_size`、`G=dcp_tp_group_size`。当前不独立模拟 Attention DP。

| 量 | vLLM | SGLang 支持的 CP 模板 |
|---|---|---|
| 单 PP stage 的 `world_size` | `T × C` | `T` |
| 非复制注意力投影的组宽 A | `T` | `T / C` |
| Prefill Q 行 | 双向分块取最长 rank，组合短请求可能复制 | 每请求 `ceil(S/C)` |
| 普通 TP FFN 行 | 保留本地行 | 先收集完整行，归约后取回本地行 |
| 每副本物理卡数 | `T × C × PP` | `T × PP` |

部署再乘 DP；EP、SP、DCP 不是额外卡数因子。EP 可覆盖单个副本的 stage world，或跨 DP 覆盖 `world × DP`。搜索 `world_size` 限制的是所有实例的合计卡数，不是这里的单段组宽。

**已纠正的结论**：不能再说“QKV、O 在任何框架都按物理 TP 切分”，也不能说“只要 CP>1 就完整复制所有权重”。固定 TP 位置时，CP rank 持有相同的权重分片、处理不同查询位置；只有 `A=1` 或本来就是复制层时才是整份。O 只对同一批位置的部分和归约。普通 FFN 仍按 T，EP MoE 走 dispatch/combine，不叠加一份相同的 FFN Gather。

- **PCP**：`infer_shapes(seq=...)` 传全局查询长度。vLLM 在 embedding 前切行，SGLang 在 embedding 后、QKV 前切行。RoPE、索引器查询、Attention、O 保留本地行，K/V 按可见上下文恢复。奇数长度不可用 `本地长度 × C` 恢复有效长度。最后一次 `pcp_hidden_gather` 不乘层数，LM Head 每请求一次不再除 C。
- **DCP**：标准非复制 Q 路径 `G=max(1,D//C)`，`HP=A//G`。投影和 Prefill Attention 使用 `Hq/A`，Decode Attention 使用 `Hq/HP`。普通 Decode 每序列当前 Q 仍为 1；历史 KV 约 `ceil(KV/D)`。TP8、DCP4、128 头时投影 16 头，收集后 64 头，局部扫描 1/4 历史，再恢复到 16 头。不能再把 Attention FLOPs 除以 4。
- **通信**：独立 DCP 典型为 Q AllGather → 局部 Attention → LSE AllGather → 校正后 ReduceScatter；vLLM 组合路径按 DCP AllReduce 建模，跨 TP 时再取本地头。稀疏 Top-K、索引 K 和 Scale、当前 latent 与 RoPE K、已有历史缓存要分开核对。布局视图本身零成本，链路由 [Layer 接入的通信节点](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/context.py) 计一次。模型固定以 Prefill 的 A 切 Q、按需收集 KV，属于阶段近似，并不覆盖所有稀疏后端的 Prefill Q Gather。
- **约束**：独立 DCP 必须整除 TP。普通 GQA/MQA 的 `D>1` 需有足够 KV 副本且每组 Q 头可整分；MLA 不套该上限。vLLM PCP 限兼容 MLA，组合 D 取 1、C 或 `T×C`，同时开启需兼容稀疏 MLA。SGLang 要求 C 整除 T，暂不组合 PCP 与 DCP/SP；普通 TP 的 Qwen2、Llama 不套用 DeepSeek 的 PCP 假设。
- **SP**：见 [sequence.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/sequence.py)。只改写满足阈值、整除、形状和次数条件的 `AllReduce → Norm` 为 `ReduceScatter → 局部 Norm → AllGather`；不把全图 `ExecutionContext.seq` 或持久 KV 再除以 SP。当前 SGLang SP 限 Prefill。

### 可手算的投影回归

以 V3.2、128 头、输入 2048 为例，Q_B 每头宽 192、吸收 V 后每头宽 128。`Q_A=[1536,7168]`、`KV_A=[576,7168]` 保持复制。下表为前次 CLI/Excel 交叉核验的维度，**不代表所有配置都能装入显存**。

| 框架与 TP/PCP/DCP | A | Prefill 查询长度 | Q_B 权重 | O 输入末维 | Decode 计算头数 |
|---|---:|---:|---|---:|---:|
| SGLang 4/2/1 | 2 | 1024 | `[12288,1536]` | 8192 | 64 |
| SGLang 4/4/1 | 1 | 512 | `[24576,1536]` | 16384 | 128 |
| vLLM 1/4/1 | 1 | 512 | `[24576,1536]` | 16384 | 128 |
| vLLM 4/2/8 | 4 | 1024 | `[6144,1536]` | 4096 | 128 |
| vLLM 8/1/4 | 8 | 2048 | `[3072,1536]` | 2048 | 64 |

SGLang 固定 TP4 从 PCP1 到 PCP2：Q_B 行数减半、权重输出宽度翻倍，整齐分块时单卡 Prefill GEMM FLOPs 不变，权重读取增大。复制的 Q_A 权重不变、计算减半。检查这个例子比只看总 TTFT 更容易发现重复缩放。V4 还需检查本地 `o_groups/A`、哈希路由 Token ID 与 EP 回聚是否去掉 padding。

依据与适用范围：[vLLM v0.31.0 并行约束](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/config/parallel.py#L564-L577)、[vLLM V3.2 注意力](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/attention.py#L463-L614)、[SGLang MLA 投影](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/models/deepseek_v2.py#L2484-L2617)、[CP 输入切分](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/layers/cp/utils.py#L342-L373)、[FFN 边界](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/layers/layer_boundary/contracts.py#L225-L235)。SGLang 引用的是当时的 `main`，会漂移。更多限制见[并行指南](../feature/parallel/README.md)。

## 6. 时间、通信和推荐结果怎样对账

### 6.1 调度和 Profile

1. `infer.prefill` 与 `infer.decode` 各自的 `input_tokens`、`num_requests` 独立回退到 `infer.input_tokens`、`framework.batch.num_requests`。Decode 输入长度是开始生成前的历史，不是每步查询长度。平均步还要考虑系统提示、已生成长度和 DCP。
2. Prefill 受每副本请求、`max_num_seqs`、Token 预算和分块宽度约束。TTFT 是首批完成整个输入，不是第一块完成。`compute.prefill_flops` 保留每副本全部请求的模型级工作量，`prefill_batch_flops` 是首批口径。TPOT 是稳态同步一步，不能再除以 Batch。
3. [通信算子](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/communication_operator.py)使用远端比例 `r=(组宽−1)/组宽`。AllReduce 约 `2×输入字节×r`，AllGather 为 `输出字节×r`，ReduceScatter 为 `输入字节×r`。Dispatch/Combine 只算相应激活。PP 的 Send 读与 Receive 写各有本地时间，同一传输端到端只计一次。
4. PP 按商余分层，28 层分 8 段应为 `4,4,4,4,3,3,3,3`。分块调度中两端均就绪才能传输，传输占用双方。等长、无通信时，P 段、M 块、每段每块成本 C 的关键路径为 `(P+M−1)C`，不是 `P×M×C`。非整齐尾块和累计 KV 使用实际调度，不套这个简式。
5. Excel 的「热点分析」以去重后的串行工作量归一化；「算子明细」表尾 E2E 可按 PP 关键路径计时，二者不必相等。用列名读取，不固定 A/B 列。`本地序长` 是普通 TP FFN 参考长度；`每卡查询序长` 才是本地 Q 行数。CP 通信算子只计链路，不代表所有打包与同步开销。[Profile 字段说明](../feature/profile/README.md)

### 6.2 搜索、PD 实例比与吞吐

[搜索实现](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/deploy/search)先校验并行、模型、上下文、预算、显存和并发，再用各候选的实际本地 Batch 计时。输出 `min_ranks`、`min_ttft`、`min_tpot`、`max_tps`、`max_tps_per_rank`。只在给定候选集合中最优。`analyze` 的 TPS 是 Decode 吞吐；`search` 是系统输出吞吐。`compute.ttft_s` 用秒，Excel 和搜索用毫秒。

令 P、D 实例数为 `Np, Nd`，阶段请求量为 `Cp, Cd`，每实例批量上限为 `bp, bd`。以下采用毫秒和当前项目的 OSL 步口径：

```text
Bp = min(Cp, Np×bp) / Np                Bd = min(Cd, Nd×bd) / Nd
μp = 1000×Bp / TTFTp                   μd = 1000×Bd / (OSL×TPOTd)
target_p_per_d = μd/μp = Bd×TTFTp / (Bp×OSL×TPOTd)
actual_p_per_d = Np/Nd                 pd_balance_ratio = actual_p_per_d / target_p_per_d
Rp = Np×μp                             Rd = Nd×μd
tKV_ms = KV字节/(有效GB/s×10^6) + 启动μs/1000
Rkv = 1000/tKV_ms                      RPS分离 = min(Rp, Rd, Rkv)
RPS部署 = 1/(1/Rp + 1/Rd)             TPS = RPS×OSL
```

`TTFTp` 是单实例 Prefill 一批的服务时间，不是 SLA 上限或包含排队和传输的搜索 TTFT。ISL 通过服务时间体现，若用输入、输出 TPS 代换则显式出现 `ISL/OSL`。实例比不等于物理卡比；连续目标不能直接取整。平衡度小于 1 表示 P 供给不足，大于 1 表示 D 较慢。三侧容量利用率为 `RPS分离/对应资源RPS`，不是 GPU 利用率。搜索以最后一波 Prefill 为准，分离时另加交接成本。详见 [PD 配比推导](../feature/parallel/pd-instance-ratio-zh.md)与[搜索说明](../feature/search/README.md)。

<a id="reproduce"></a>
## 7. 可复现基线与历史验证

从仓库根目录运行。新环境先按[安装说明](https://github.com/ALLINLLM/llm_simulator/blob/master/README.md)安装依赖；以下假设已有 `.venv`。示例使用临时目录，不覆盖已有报告。不要把远端模型 ID 的 V4 示例当作离线用例。

```bash
export HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1
uv run --locked --extra dev pytest -q --tb=short
git diff --check
source .venv/bin/activate
OUT=$(mktemp -d)
printf '本次报告目录：%s\n' "$OUT"
llmsim list-backends
for case in search analyze_cp analyze_parallel analyze_shared_ep analyze_deepseek_v41 analyze_kimi analyze_mixed_dtype; do
    llmsim analyze -c "examples/$case.yaml" -o "$OUT/$case"
    llmsim profile -c "examples/$case.yaml" -o "$OUT/$case"
done
llmsim search -c examples/search.yaml -o "$OUT/search"
llmsim search -c examples/analyze_shared_ep.yaml -o "$OUT/analyze_shared_ep"
llmsim infershape -c examples/analyze_parallel.yaml -o "$OUT/expanded" --expand
```

在同一终端回读文件，避免只看退出码。`openpyxl` 仅用于独立回读，导出使用项目内的 OpenXML 写入器。

```bash
python - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path
from openpyxl import load_workbook
root = Path(sys.argv[1])
for case in ('search', 'analyze_cp'):
    folder = root / case
    report = json.loads((folder / 'report.json').read_text())
    graph = json.loads((folder / 'graph.json').read_text())
    assert not graph['issues'], graph['issues']
    wb = load_workbook(folder / 'profile.xlsx', data_only=True)
    assert wb.sheetnames == ['算子明细', '热点分析']
    rows = list(wb.worksheets[0].values)
    wb.close()
    c = report['compute']
    times = {'TTFT': c['ttft_s'] * 1000, 'TPOT': c['tpot_ms']}
    for name, ms in times.items():
        cell = next(r[2] for r in rows if r[0] == name and isinstance(r[2], (int, float)))
        assert math.isclose(cell, ms, rel_tol=1e-7), (case, name, cell, ms)
    print(case, report['memory']['fits_single'], times)
s = json.loads((root / 'search/search.json').read_text())
assert s['status'] == 'ok', s['rejections']
plans = s['recommendations']['overall']
print('最少卡', plans['min_ranks']['ranks'], '最高 TPS', plans['max_tps']['tps'])
PY
```

### 2026-12-28：需求 39–41，硬件配置分层与培训

- `hardware` 是场景中设备相关输入的唯一位置。[后端](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/hardware.py) 持有 `HardwareConfig`、CPU、互联与设备标定；[配置包](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/config) 负责框架、推理负载、场景策略与组合。旧顶层硬件键直接报错。YAML 并行设置只读 `framework.parallel`，支持 `prefill` / `decode` 阶段覆盖，不再解析 `cp_mode`、`cp_size`、`sp_size` 别名。详见[迁移表](../feature/README.md#python-导入迁移表)。
- `sc.hardware.calibration` 与 `sc.calibration` 互不覆盖，`sc.hardware.link_bandwidth(gpu)` 供图计时、解析估算与搜索使用。`search.kv_bandwidth_gbps` 是跨池交接假设，不复用卡间带宽。报告 `compute.hardware` 与模型快照包含 CPU 和生效的设备校准值。
- [培训讲义](../training/README.md) 配套[自定义设备场景](../training/lab/scene.yaml)。只将 HBM 利用率从 0.80 降至 0.40，首块图一致，TPOT 从 3.5971 变为 7.0357 ms。只降低跨池带宽，最高 TPS 方案从分离变为部署。两项均是敏感性实验，不是设备压测。
- 当前工作树 7 组分析和报表、2 组搜索、1 份展开图对照迁移前：22 份 JSON 除新增硬件快照字段和移除 `cp_mode`、`cp_size` 外一致，7 份 Excel 的两张工作表逐单元格一致。H200 上 V4.1、Kimi 示例超容，不作可部署基线。离线构建 wheel 并从独立目录导入，确认两个包的 4 份 YAML 可用，以上对账通过。
- 本轮回归 **514 passed，19 subtests passed**。复跑培训实验和 16 份示例分析（V4 用本地配置副本），其中 8 份 `fits_single=false`，属于容量告警，不能按命令退出码判断是否可部署。

### WSL 差异复核

以 `73cecc7` 为共同基线，选择性移植全模型/单卡统计、部署卡数和 EP 有效计算。V3 TP8/EP8 的全模型参数应为 682,636,465,152，本地分片参数为 98,625,442,816；DP4 部署需 32 张卡。保留现有 FP32 Scale、分阶段 Attention、通信流量及独立 DP 拓扑，不对所有场景假定跨 DP 共享。回归见 `test_engine_cli.py`、`test_memory.py`、`test_base_profile.py`、`test_deepseek_layers.py`。

### 2026-12-28：清除纯兼容入口

删除 11 个无独立实现的文件（含 `comm/`、`config/gpu/`），取消 11 条动态模块别名和旧的跨层转发；保留包级公共 API、层与算子注册、设备目录的按需加载及配置解析。Python 脚本按[导入迁移表](../feature/README.md#python-导入迁移表)更新，历史章节中提到的旧入口不再生效。

[架构回归](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_architecture.py) 检查旧路径不可导入、包内引用实际存在、非包入口文件有独立实现，以及显式依赖无环。离线 **494 passed，19 subtests passed**。独立安装 wheel 后验证 19 条已退役模块路径不可导入；对照清理前的七组 CLI 场景（含 V4.1、无图 Kimi 和混合精度），JSON 与两张 Excel 表的单元格值、两组搜索结果和 SP 展开图均一致。

### 2026-12-28：V4 / V4.1 折叠路由计次

在下方滑窗修正基础上，单独修复 V4 折叠图将首个 CSA 的哈希路由复制到全部 CSA 的问题。[模型](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/deepseek.py) 按注意力与 MLP 类型联合折叠，[层](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/v4.py) 仅为有多种路由的注意力模板增加 MLP 后缀。未改计时或报表。[构图回归](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_builder.py) 覆盖自定义非连续调度和命名唯一性，[阶段回归](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_v4_sparse.py) 核对 PP4 各段路由及整步工作量。

沿用下方离线配置，V4 折叠图每阶段哈希路由 32 → 3 次、普通专家 Top-K 29 → 58 次；总调用次数、FLOPs、链路和容量不变。首批 Prefill 与稳态 Decode 的 HBM 分别减少 13,147,904 B 和 11,262,208 B，模拟 TTFT 315.174198 → 315.170774 ms，TPOT 27.291675 → 27.288742 ms，与展开图一致。V4 展开图和 V4.1 两种图的工作量与时间未变。

离线 **480 passed，19 subtests passed**。四组 `analyze` 图无 `issues`，折叠与展开的阶段工作量、权重及容量一致；两组折叠 `profile.xlsx` 时间与 JSON 一致。

### 2026-12-28：V4 / V4.1 滑窗数据边修正

重构前的 `deepseek_layers.py` 和拆分后的 [v4_sparse.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/v4_sparse.py) 都存在 Q 绕过 RoPE、K 重复拼接的问题。在同一工作树分两步验证：先仅将 `concat_q` 的第二个输入改为 `mla_q_mh_normr_o`，每阶段消费旋转结果的逻辑层数从 0 变为 61，工作量和时间不变；再删除第二个 `swa_concat_k`，保留窗口 Top-K 和注意力共享 K/V。未修改计时、校准或报表。见[数据边说明](../feature/layer/README.md#v4--v41-滑窗的生产者与消费者)和[阶段图回归](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_v4_sparse.py)。

复现：`llmsim analyze -c examples/analyze_deepseek_v41.yaml -o <临时目录>`，展开另加 `--expand`；V4 使用 `examples/analyze_deepseek_v4.yaml` 的临时副本，仅将 `model` 改为本地 `examples/models/deepseek-v4`。H200、TP8/EP8/PP4、FP8 权重配置，滑窗拼接为 BF16。下表为修正前 → 后的静态模拟值；两个样例的容量预算都超过 141 GB/卡，不代表可部署或实测耗时。

| 模型与图 | Prefill / Decode 总调用次数 | TTFT（ms） | TPOT（ms） |
|---|---|---:|---:|
| V4 折叠 | 3262 → 3201 / 3353 → 3292 | 315.440711 → 315.174198 | 27.293757 → 27.291675 |
| V4 展开 | 3262 → 3201 / 3353 → 3292 | 315.437287 → 315.170774 | 27.290824 → 27.288742 |
| V4.1 折叠、展开 | 3243 → 3182 / 3333 → 3272 | 318.460595 → 318.194082 | 27.433222 → 27.431140 |

四组的 `swa_concat_k` 节点数在折叠图由 10 降至 5，在展开图由 122 降至 61。按层计次后每阶段少 61 次，首批 Prefill（4×2048）少 `1,023,410,176 B` HBM，稳态 Decode（64×1）每步少 `7,995,392 B`；FLOPs、链路字节、权重、KV 容量和总显存均不变。`memory.traffic_gb` 取独立的 1×2048 容量窗口，减少 0.255852544 GB。V4 两种图原有的 `hash_moe_router` / `topk` 计次差异不属于此修正，按同一模式比较前后值。

离线 **476 passed，19 subtests passed**。四组导出图均无 `issues`，首步算子工作量与模型一致；两份折叠图的 `profile.xlsx` 延迟与 `report.json` 一致。

### 2026-12-28：需求 38 与模型量化归位

- [通用层](../feature/layer/README.md#按层职责定位实现) 提取公共规格、Linear、Embedding、Attention、MoE 与 Decoder。Dense 和 MoE 共享注意力前缀；权重、Scale 的普通分片复用 `WeightSpec.shard`，融合 QKV 仍按头切分。DeepSeek 按 MLA、Indexer、V4 稀疏注意力与 mHC 分工。旧层模块在后续入口清理中移除。
- [搜索](../feature/search/README.md) 分离候选、约束、方案计算和目标排序，保留原 CLI 和 `search_deployments`。权重统计继续使用 [statistics/weights.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/statistics/weights.py)，不再增加同义统计模块。
- [模型量化](../feature/model/memory-quantization.md) 使用 `model.metadata.quant` 与 `model.metadata.dtypes`，旧 `comm.quant` 在后续清理中移除。

离线回归 **452 passed，19 subtests passed**。重新构建并隔离安装 wheel，验证新旧量化和层入口对象一致。六组原有场景的 JSON、两张 Excel 表数据、两组搜索与 SP 展开图均与拆分前一致；混合精度场景的安装包与当前源码输出一致。V4 滑窗中重复的 `swa_concat_k` 以及 `concat_q` 使用旋转前分量是原有行为，此轮只拆分模块，未改动这两条数据边。

### 2026-12-28：模型目录按职责归组

[模型目录导航](../feature/model/README.md#模型代码目录) 列出七个一级子包。原先根目录的配置解析、图与并行规格、执行上下文和各类统计分别归入 `metadata/`、`structure/`、`execution/` 和 `statistics/`。层级并行改写归 `layers/parallel/`。当时为旧路径提供过别名，后续清理已移除。

新代码从 `llmsim.model.structure` 导入 `Graph`、`ModelSpec` 和 `ParallelConfig`，从 `llmsim.model.execution` 获取阶段图，从 `llmsim.model.statistics` 获取工作量。调整模块位置时同步检查 [架构测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_architecture.py) 以及安装包的正式入口。

目录迁移后离线回归 **448 passed，19 subtests passed**。构建 wheel 并安装到独立目录，核验 11 条旧模块路径与新模块身份一致、CP 分析正常。六组场景的 JSON 和两张 Excel 工作表、两组搜索结果及 SP 展开图与迁移前一致。

### 2026-12-28：全项目依赖与职责复查

- **模型**：共用类型与精度规则放在 [attributes.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/attributes.py)，配置入口仍为 [parser.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/parser.py)。注册表按已知 `model_type`、`architectures`、通用兜底的次序只选一次类，修复只给 DeepSeek V3.2、V4 或 V4.1 类名时误回退 V3。DeepSeek 整模装配归 [models/deepseek.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/deepseek.py)，层不构造 ModelSpec。
- **模拟与报表**：Worker 装配，Sim 统一调度、校准、计时和分析。搜索和单场景都调用 `estimate_compute()`，不读取工作表首行推断批量。`report.py` 与 `profile/report.py` 分别处理分析报告和 Excel。通用 IO 不加载业务模块；GPU 峰值公式归后端，默认设备表按需加载。导入不设置日志处理器或故障处理器。
- **历史验证**：当时保留的转发入口现已移除。新增 [test_architecture.py](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_architecture.py)，检查显式依赖环（不含纯类型导入和惰性兼容别名）、路由优先级、报表隔离及导入副作用。离线 **436 passed，19 subtests passed**。六组 CLI 覆盖图模型和无图模型，以下四组基线的 JSON 与 Excel 明细保持一致。离线构建 wheel，安装至独立目录后验证兼容导入与 CP 分析。

### 2026-12-28：需求 34–37，模型是唯一语义来源

- [OperatorWork](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/work.py) 是算子工作量的只读记录。向量 FLOPs、Embedding 查表、路由命中、Scale、HBM 和链路字节归算子；Profile 只根据设备和校准参数计时，不再定位锚点、改 Shape 或补通信。
- [Layer](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/layers) 负责 SP、14 种 CP 通信和 PP 分段。组合 CP 先收集当前 K，再恢复缓存；独立 DCP 的局部 Top-K 经显式打包、收集和合并。折叠 PP 出口连接下一段入口，重用模板时隔离同名激活。
- [Model](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/inference.py) 按 [ExecutionContext](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/context.py) 推导阶段图并处理折叠计数。[统计](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/statistics) 区分原始工作量和容量，实际匹配 SP 才折算激活。`compute.comm_time_s` 为首批 Prefill 加一次 Decode 的去重链路服务时间，不是流水线关键路径。没有明细计时时也使用同一调度批次及专家池有效请求数。
- [并行校验](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/parallel.py) 统一构图、分析、Profile、搜索和部署入口。Search 先按物理卡数筛选，再按模型拒绝原因分类。图包只负责导出，不再维护第二套推图逻辑。
- 离线回归 **425 passed，19 subtests passed**。新增 [模型执行与边界测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_model_execution.py)。首步 `graph.json` 的 `execution` 与 `operators[].work` 可直接和相同执行步骤对账。四组 CLI 的 656 行 Excel 算子名称、次数、FLOPs、HBM、链路和去重字节与模型逐项一致，报告时间与 JSON 一致，图均无 issues；展开 SP 图有 57 个 ReduceScatter。下表是本次静态估算，并非设备实测。

| 示例 | Excel 明细行 | TTFT ms | TPOT ms | 每卡 GB | 搜索最少卡 / 最高 TPS |
|---|---:|---:|---:|---:|---:|
| `search` | 173 | 301.9682 | 3.5971 | 11.7153 | 2 / 12480.84 |
| `analyze_cp` | 263 | 84.7953 | 28.2050 | 188.4003 | 未运行搜索 |
| `analyze_parallel` | 42 | 58.9035 | 1.5900 | 35.4146 | 未运行搜索 |
| `analyze_shared_ep` | 178 | 242.0509 | 8.7188 | 106.1015 | 8 / 563.92 |

仍是近似：布局打包不另计 HBM，激活按比例估算而非完整生命周期，解析路径没有真实算子图。下方早期快照只用于版本对照。

### 需求 33：SP 移入模型层

`ModelSpec.operator_groups()` 统一展开 [SP](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/sequence.py)，`infer_shapes` 依本步基础图选择布局并重建激活边。`graph.json`、`model.json`、图级 FLOPs、访存和 Profile 因而使用相同的 RS → Norm → AG。折叠 PP 按最近一次写入匹配消费者，重复推图先清理旧布局。首批调度由 [sim/workload.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/workload.py) 共享；Profile 不再单独改图。回归见 [test_sequence_parallel.py](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_sequence_parallel.py)。

### 跨 DP 专家池与 Dispatch 打包

[示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_shared_ep.yaml) 以 EP 宽度选择共享池。调度层传入有效 `pool_batch`；Dispatch 的整数行数用于存储，分数任务量保存在阶段图张量上，GroupMatmul 不再推断并行比例。原图、Prefill 和 Decode 不能复用可变的路由统计。`search` 在共享模式下按候选 DP 重建权重和计时。回归见 `test_comm_operators.py`、`test_deepseek_layers.py`、`test_profile.py` 和 `test_search.py`。

### MoE 专家命中与 HBM 读取修正

[建模设计与复现](../feature/model/moe.md)：`ExpertLoad` 记录单次调用的有效任务、整数容量、常驻槽位和去重命中数。EP=1 从本地 TopK 统计；EP>1 取全池有效 token，融合共享专家单独计。两次 GroupMatmul 不再从 Rank 推断 TopK；B 及有专家轴的 Scale 按命中数读取，常驻权重不打折。解析模型同步修正 Decode 权重带宽下限。回归见 `tests/test_expert_load.py`。

采用均匀路由、命中权重只读一次的静态假设，本轮 [共享池示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_shared_ep.yaml) Decode 每卡 5.625 对、6 行容量、4.822114 个命中专家，58 层 W13/W2 权重和 Scale 合计 12.320 GB，TPOT 8.719 ms，权重容量仍为 104.758 GB。`analyze_cp.yaml` 的 TPOT 现为 28.205 ms，以下保留旧计费方式的历史数据，不作当前阈值。

### 2026-12-25 工作树复测

Python 3.12.3、openpyxl 3.1.5。离线 **379 passed，19 subtests passed**。两份折叠图均无 `issues`，两张工作表可读，Excel 的 TTFT/TPOT 与各自 JSON 一致。以下是静态估算值，变更配置、实现或校准后需要重测，不是固定验收阈值。

| 基线 | 主要配置 | 单卡权重 GB | 单卡总量 GB | TTFT ms | TPOT ms |
|---|---|---:|---:|---:|---:|
| [search.yaml](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml) 的 analyze | Qwen2.5-7B、H200、TP2 PP2、P8 D48、ISL4096、OSL256、chunk1024 | 3.8078 | 11.7153 | 301.9682 | 3.5971 |
| [analyze_cp.yaml](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_cp.yaml) | DeepSeek V3.2、B300、vLLM TP4 PCP4 DCP4、ISL2048、OSL512 | 182.4565 | 188.4003 | 84.7953 | 31.5541 |

`search.yaml` 的搜索范围为 1–8 卡，TTFT≤800 ms、TPOT≤20 ms。总体最少 2 卡；最高 TPS 为 PD 分离，P 侧 TP2×3 实例、D 侧 TP2×1 实例，共 8 卡。TTFT 201.7525 ms、TPOT 3.5945 ms、输出约 12,480.84 TPS。目标比 3.2098，实际 3:1，平衡度 0.9346，P/D/KV 容量约 48.75/52.16/212.42 RPS，瓶颈为 P。**P 的最忙批量为 3，平均有效批量为 8/3**；二者混用会算错目标比。

### 历史排错记录（用于复查，不是本次实测）

- 用例演进：早期 Excel/通信 321 → SP/CP 与流水线 333 → 搜索 343 → FP8 Scale 350 → PD 诊断 356 → 阶段头布局 370 → 投影、通信与搜索校验 379。各阶段测试集合不同，不据此判断精度或速度提升。
- 早期表格把列顺序当契约，移动公共字段后测试失败；已改用列名。回读短表尾时要区分数字汇总行与同名说明行。
- 曾把整个模型 FLOPs 除以 PCP，连采样 LM Head 也缩小；曾把 `ctx` 在 O 之前恢复为全长；曾拿 TP1 的图估算 TP4 显存。新回归分别检查采样、实际权重/行数、拓扑变更必须重建，不能只改预期总时间。
- 先前用 4097 Token、chunk1024、PP4 检验最后 1 Token 的 Prefill 尾块，重叠只影响 Prefill，不应改变相同 Decode 步。此前还核验了 V3.2 五组投影维度；其中 vLLM TP1 PCP4 在该 B300 场景显存不满足，不能当作可部署建议。

<a id="next"></a>
## 8. 下一轮优化建议（尚未完成）

| 顺序 | 工作 | 建议验收方式 |
|---|---|---|
| 1 | 明确框架版本与 CP 变体。区分默认 Q Gather、复制 Q 投影、SGLang Decode 临时重切权重、vLLM 稀疏 Prefill 和混合批次路径。 | 固定上游 commit、模型和开关；逐项对照投影权重、执行时分片、Q/KV 行、通信组、次数和字节。默认关闭新增变体时原基线可复现。 |
| 2 | 校准显存与通信。当前 PP 权重按平均分摊，激活是代理，链路模型不表达所有节点内外拓扑、拥塞、布局转换及融合开销。 | 分 stage 记录峰值并用最重卡判定容量；分别验证单机、多机、短消息启动成本和大消息带宽。先查公式和字节，再拟合系数。 |
| 3 | 用真实负载校准性能。静态 Roofline 不能表达所有 kernel 的形状敏感性、排队、连续批处理和计算通信重叠。 | 在有授权的实测环境固定模型、版本、精度、硬件、Batch、ISL/OSL 与并行；保留独立验证集，分别报告 TTFT、TPOT、TPS 误差。无实测时明确标为模拟。 |
| 4 | 改进 PD 容量与搜索。现有模型按一批服务时间和共享 KV 链路估计，不能直接预测线上尾延迟。 | 区分首批完成与稳态出批间隔，验证 OSL 与 OSL−1 约定、并发不足、网络瓶颈及整数预算；用小空间穷举校验优化后的搜索不漏最优候选。 |
| 5 | 扩展模型、后端及回归数据。通用模板并非目标框架支持声明。 | 新模型先加最小本地配置、解析和 Shape/权重手算测试，再接 Profile、搜索和示例。新增硬件保留规格来源、单位和精度档位；缺能力时明确报错。 |

**按改动选测试**：图和权重看 [IR](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_ir_assembly.py)、[混合精度](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_mixed_dtype_weights.py)、[多模型形状](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_infershape_moe_all.py)；无图分支看 [Base](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_base_profile.py)；容量看 [memory](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_memory.py)；框架选项看 [config](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_sim_config.py) 和 [deploy](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_deploy.py)。修改公共公式后仍要跑完整套件，尤其对比折叠/展开、奇数长度、阶段切换、纯 CP、TP×CP、独立 DCP、PP、EP 及无图路径。

<a id="append"></a>
## 9. 后续追加记录模板

后续版本在本节下追加，已被取代的结论标明原因和替代版本。当前使用方法写在对应的 [feature 文档](../feature/README.md)，这里只保留决策、证据、结果与边界。不要保存令牌、私有模型访问凭据或原始会话日志。

```text
日期 / 版本 / 工作树状态：
问题与最小复现（模型、硬件、框架版本、精度、并行、Batch、ISL/OSL）：
依据（源码版本、公式、实测来源及单位）：
旧行为 → 新行为，涉及模块与兼容性：
手算不变量、回归命令与结果（含失败、未测项）：
同配置前后对比（权重、KV、HBM、链路、TTFT、TPOT、TPS）：
已知局限、下一步、相关文档 / 测试 / 提交：
```
