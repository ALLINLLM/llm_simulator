# 并行配置、通信和流水线

[功能索引](../README.md) · [分阶段负载](../config/README.md) · [PD 配比](pd-instance-ratio-zh.md) · [CP 通信实现](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/context.py)

选并行度先回答两个问题：**哪些维度增加物理设备，哪些只是重新分配已有设备上的工作？** 然后再看权重、KV 和激活各按什么方式切分。

TP、EP、PP 和上下文通信共用 `hardware.interconnect_bw_gbps` 或设备表的卡间带宽，图上通信再应用设备标定。PD 分离时 `search.kv_bandwidth_gbps` 是独立的跨池共享有效带宽，见[慢链路实验](../../training/deployment.md)。

## 1. 先算总卡数

| 框架 | `parallel.world_size`（一个 PP 段） | `parallel.total_cards`（一个副本） | 含 DP 的部署总卡数 |
|---|---:|---:|---:|
| vLLM | TP × PCP | TP × PCP × PP | TP × PCP × PP × DP |
| SGLang | TP | TP × PP | TP × PP × DP |

这是本项目采用的拓扑。SP、DCP 和当前 EP 不额外乘卡数。`search.world_size` 则是**整个部署**的物理卡数约束，分离时 P 和 D 相加。模型分析中的 DP 是同一模型的副本数，不等于把模型拆成 Prefill 和 Decode 两池。

| 参数 | 切分对象与收益 | 成本与约束 |
|---|---|---|
| `tp_size` | 张量并行：分投影权重、Q 头等，降低每卡工作量 | 行并行归约、词表收集；TP 超过 KV 头数时可能复制 KV 头 |
| `pp_size` | 流水线并行：分层，每段只承担部分层 | 边界 Send/Receive、填充和排空；一个 token 仍需经过所有段 |
| `dp_size` | 数据并行：复制稠密部分，分摊请求 | 增加总卡数；专家是否跨 DP 切分由 EP 组宽决定 |
| `ep_size` | 专家并行：分配 MoE 专家 | `1` 关闭；`world_size` 副本内分发；`world_size × DP` 跨副本共享专家池 |
| `enable_sp`、`sp_min_tokens` | 序列并行：切分匹配的 Norm 等局部激活 | 复用 TP，要求 TP>1、满足阈值且 token 数可整分；`sp_size` 由模型派生为 1 或 TP，不是 YAML 输入 |
| `pcp_size` | Prefill 上下文并行：切查询 token，收集必要数据 | vLLM 下增加单段卡数；SGLang 下复用 TP；不单独缩小持久 KV |
| `dcp_size` | Decode 上下文并行：持久 KV 及注意力历史扫描分片 | 复用已有 rank，可能需要收集 Q、LSE 和合并输出；不能将 FFN 整体除以 DCP |

### Prefill 与 Decode 使用不同并行配置

`framework.parallel` 中可以声明公共并行字段，并用 `prefill`、`decode` 子块覆盖任意字段。未覆盖的字段继承公共值：

```yaml
framework:
  parallel:
    tp_size: 4
    pp_size: 1
    dp_size: 1
    prefill:
      tp_size: 8
      pcp_size: 2
    decode:
      tp_size: 2
      dp_size: 4
      dcp_size: 2
```

Worker 会在模型构建阶段分别物化两套阶段模型；Prefill 和 Decode 的权重分片、Attention 头布局、PP/CP/SP 通信和执行 shape 均按各自的配置生成。`framework.parallel` 在 Python 中仍表示 Prefill 配置；阶段相关代码应使用 `parallel_for(prefill=True/False)`，不要在 Profile 或报表中手动修改并行度。

阶段并行变化的成本口径如下：Prefill 使用 Prefill 的批量、PP 和通信布局；Decode 使用 Decode 的批量、DCP、KV 分片和 Decode 权重读取；持久 KV Cache 按 Decode 布局预留；显存权重按两个阶段中更重的本地副本预算。不同阶段的 `total_cards` 和部署卡数会分别保留在报告中。

#### DP 与 EP 共享专家池

[共享池示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_shared_ep.yaml) 使用 `tp_size: 2, dp_size: 4, ep_size: 8`，PP=PCP=1，共 8 卡。改成 `ep_size: 2` 时仍是 8 卡，但每个 DP 副本各有一个两卡专家池。两种模式都不会在专家 GEMM 内再乘 DP 或除 EP。这里只模拟整个 DP 组共享，不支持部分副本组池，也不代表目标框架版本能直接按该拓扑启动。

- **调度**：共享池使用本步实际汇集的请求数，即 `min(阶段请求数, 本地批量 × DP)`，独立池只取一个副本的本地批量。没有调度信息而直接调用 `infer_shapes` 时，可用 `pool_batch` 覆盖各副本均满的默认假设。
- **分发**：均衡路由下，每卡 `effective_pairs = 池内请求数 × 本地序长 × TopK × 分片数 / EP`。TopK 含融合的共享专家；分片数只在 PCP Prefill 时为 PCP，其余为 1。延续 PCP 最长分片的近似，不预测真实路由倾斜。
- **计算与回聚**：Dispatch 打包成 `[ceil(effective_pairs), H]`，只按整数行估算缓冲区和 HBM。两次专家 GEMM 使用同一有效对数，Combine 按原始索引恢复 `[B, S, TopK, H]`，再归约 TopK。两次通信都按平均有效对数估算远端载荷。

例如上面的 V3 配置中，Decode 5 个请求分成 `[2,1,1,1]`，每个 token 选择 8 个路由专家并融合 1 个共享专家。每卡平均 `5 × 9 / 8 = 5.625` 对，分配 6 行；不能把 2 个请求乘 4 当成 8 个有效请求。`profile.xlsx` 的 Dispatch 备注显示单次有效对数与分配行数。5.625 对不等于 5.625 个不同专家；本例每卡预计命中 4.822 个专家，见 [MoE 权重读取推导](../model/moe.md)。

### 1.1 TP、PCP 和 DCP 分别切什么？

以注意力计算为例，**TP 切投影权重和注意力头，PCP 分担本轮输入的查询 token，DCP 分担需要保留和读取的历史 KV token**。PCP 和 DCP 都是上下文并行（Context Parallelism），不是第 3 节所说的 P、D 分离部署。两者均可在同一个模型实例内使用。

| 对比项 | PCP（Prefill Context Parallelism） | DCP（Decode Context Parallelism） |
|---|---|---|
| 主要场景 | 长提示词、长输入块，希望降低首批 TTFT | 长历史、大并发，希望降低每卡 KV 容量与读取量 |
| 如何分工 | 各 rank 处理不同的查询位置，并取得这些查询所需的 K/V | 各 rank 持有不同的 KV 分片，对相同查询计算局部注意力，再合并结果 |
| 不应怎样估算 | 不能因为查询长度变短，就把可见上下文或持久 KV 容量也除以 PCP | 不能将权重、FFN 或整个模型的 FLOPs 再除以 DCP |
| 主要代价 | 收集缓存写入数据、按需读回历史分片、恢复采样所需的隐藏状态 | 按需收集 Q、交换归一化信息和合并局部输出 |

例如全局输入块有 2048 个 token，均匀切为 PCP4 后，每个 rank 处理 512 个查询位置。但一个查询仍要看到因果掩码允许的所有历史位置，而不是只看本卡的 512 个 token。反过来，普通 Decode 每条序列本轮只产生 1 个查询，DCP4 切的是它要访问的历史 KV，而不是把这 1 个查询切成四份。

### 1.2 vLLM 与 SGLang 如何组织并行组？

| 项目 | vLLM | SGLang |
|---|---|---|
| PCP 参数 | `--prefill-context-parallel-size` | `--enable-prefill-cp` 与 `--attn-cp-size` |
| DCP 参数 | `--decode-context-parallel-size` | `--dcp-size` |
| PCP 与 TP | PCP 是 TP 之外的并行轴；模拟器按 PCP 切分普通 Prefill 算子的输入序列 | 从 TP 内划分 CP；在 embedding 后、QKV 前切分 token，普通 TP FFN 前恢复完整行 |
| Attention TP 组宽 | `TP` | 上游为 `TP / (Attention DP × Attention CP)`；本项目不单独模拟 Attention DP，因此为 `TP / PCP` |
| 独立 DCP（PCP=1） | 在已有 TP 组内划分 | 在 Attention TP 组内划分；本项目此时 Attention TP 等于 TP |

**独立 DCP 是 TP 内的子组。与历史 KV 切分维度正交的是逻辑 Head 并行维度（HP），不是原始 TP 通信组。** 例如 TP8、PCP1、DCP4，按 128 个 Q 头举例，收集 Q 后的 Decode Attention 布局如下：

| 逻辑 Head 分片 | KV 分片 0 | KV 分片 1 | KV 分片 2 | KV 分片 3 |
|---|---|---|---|---|
| HP 0：Q 头 0–63 | rank 0 | rank 1 | rank 2 | rank 3 |
| HP 1：Q 头 64–127 | rank 4 | rank 5 | rank 6 | rank 7 |

每行是一个 DCP 组：同一批 Q 头扫描不同的 KV 分片。每列展示同一历史位置分片对应的不同 Q 头集合，不表示框架必须额外创建 HP 通信组。此时 `HP = TP / DCP = 2`，Q 投影和普通 FFN 的切分度仍是 8。

[ParallelConfig](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/config.py) 将这几种宽度分开。以下派生属性由配置计算，不是新增的 YAML 或部署参数：

| 属性 | 计算规则 | 用途 |
|---|---|---|
| `attention_tp_size` | vLLM 为 `TP`；本项目的 SGLang 为 `TP // PCP` | 非复制注意力投影的分片宽度，也是 Prefill 的头切分度；不因 DCP 再缩小 |
| `dcp_tp_group_size` | `max(1, DCP // PCP)` | 一个 DCP 组覆盖的不同 TP 位置数，决定非复制 Q 路径的 Q AllGather 组宽 |
| `decode_head_parallel_size`（HP） | `attention_tp_size // dcp_tp_group_size` | Decode Attention 的逻辑 Q 头切分度，决定每卡参与计算的 Q 头数 |

`dcp_tp_group_size` 表示 DCP 组内不同 TP 位置的数量，不是 `DCP / TP`。通用关系是 `Attention TP = HP × dcp_tp_group_size`；只有在 PCP=1 且没有独立 Attention DP 时才可直接写成 `TP = HP × DCP`。

下表以支持相应组合的 MLA 模型为例，假设总 Q 头数为 128、TP=8。vLLM 的组合模式要求兼容的稀疏 MLA。**组宽为 1 时不产生 DCP 的 Q AllGather**。

| 框架 | PCP | DCP | 单段卡数 | Attention TP | `dcp_tp_group_size` | HP | 每卡 Decode Attention Q 头数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 两者 | 1 | 1 | 8 | 8 | 1 | 8 | 16 |
| 两者 | 1 | 4 | 8 | 8 | 4 | 2 | 64 |
| 两者 | 1 | 8 | 8 | 8 | 8 | 1 | 128 |
| vLLM | 4 | 1 | 32 | 8 | 1 | 8 | 16 |
| vLLM | 4 | 4 | 32 | 8 | 1 | 8 | 16 |
| vLLM | 4 | 32 | 32 | 8 | 8 | 1 | 128 |
| SGLang | 4 | 1 | 8 | 2 | 1 | 2 | 64 |

vLLM 的 DCP=PCP 时只跨 PCP 轴，组内已有相同的 Decode Q 头；DCP=TP×PCP 时才跨完整 TP 组收集 Q。SGLang 仅开 PCP 时，模拟器按较小的 Attention TP 估算 Decode 头布局，不切 Decode 历史 KV，也不插入 DCP 通信。

### 1.3 为什么 DCP 缩短了 KV，却不一定降低 Attention FLOPs？

以 DeepSeek V3 的稠密 MLA 为例，设 Q 头数为 128、TP=8、PCP=1，历史长度为 32768。MLA 的压缩 KV 原本在 TP rank 间复制。独立 DCP4 让每个组内的 4 张卡各存约四分之一的历史，但它们原先各有不同的 16 个 Q 头。若不交换或重新计算 Q，每个头就只能看到部分历史。

| 单卡指标 | TP8 | TP8 + DCP4（Q AllGather 路径） |
|---|---:|---:|
| Q 投影输出头数 | 16 | 16 |
| 局部 Attention 计算头数 | 16 | 64 |
| 历史 KV 长度 | 32768 | 8192 |
| 计算头数 × 本地 KV 长度 | 524288 | 524288 |
| 每请求 MLA KV 容量（61 层、BF16、PP1） | 约 2.303 GB | 约 0.576 GB |

典型独立 DCP 的 `ag_rs` 路径是：**Q 投影 → Q AllGather → 局部 Attention → LSE AllGather → 校正局部输出 → ReduceScatter**。不同 KV 分片的 Softmax 分母不同，不能直接相加局部输出。LSE（LogSumExp）用于算出各分片的归一化权重，归约后每卡恢复 16 个输出头。

令 $H_Q$ 为总查询头数、$S_{KV}$ 为全局历史长度。在当前模型中，投影头数、参与 Decode Attention 计算的头数与本地 KV 长度分别为：

$$
H_{Q,\mathrm{proj}}=\frac{H_Q}{TP_{\mathrm{attn}}},\qquad
H_{Q,\mathrm{attn}}=\frac{H_Q}{HP},\qquad
S_{KV,\mathrm{local}}=\left\lceil\frac{S_{KV}}{DCP}\right\rceil
$$

### 1.4 CP 下 QKV 和 O 权重到底是复制还是切分？

**沿 CP 轴复制，沿 Attention TP 轴切分。** 用 $(p,t)$ 表示上下文分片和投影分片。固定 $t$、改变 $p$ 时，输入位置不同，但权重相同。以普通列并行 QKV、行并行 O 为例（省略转置）：

$$
QKV_{p,t}=X_p W_{QKV,t},\qquad
Y_p=\sum_{t=0}^{TP_{\mathrm{attn}}-1} C_{p,t} W_{O,t}.
$$

$C_{p,t}$ 是对应本地查询的 Attention 结果。只对**同一批位置**的部分和做归约，不能把不同 CP rank 的 token 相加。纯 CP 时 `attention_tp_size=1`，每卡持有整份 QKV 和 O 权重，O 后不需要 TP 归约。混合并行时，CP 复制的是对应的 TP 分片，不是将整张矩阵发给每张卡。

以 DeepSeek V3.2 的 128 个 Q 头、输入 2048、DCP=1 为例。`Q_B` 权重按 `[输出维, 输入维]` 存储，每头 `128+64=192`；吸收 V 后每头宽 128。下表不含 PP 和 DP：

| 框架与配置 | 卡数 | Attention TP | 每卡查询数 / Q 头数 | 每卡 `Q_B` 权重 | 每卡 O 权重 | 普通 TP FFN 行数/请求 |
|---|---:|---:|---:|---|---|---:|
| vLLM TP1 PCP4 | 4 | 1 | 512 / 128 | `[24576,1536]` | `[7168,16384]` | 512 |
| vLLM TP4 PCP2 | 8 | 4 | 1024 / 32 | `[6144,1536]` | `[7168,4096]` | 1024 |
| SGLang TP4 PCP2 | 4 | 2 | 1024 / 64 | `[12288,1536]` | `[7168,8192]` | 2048 |
| SGLang TP4 PCP4 | 4 | 1 | 512 / 128 | `[24576,1536]` | `[7168,16384]` | 2048 |

- **vLLM**：独立 PCP 轴在 embedding 前分行。每个 PCP 分片内部仍有完整 TP 组，普通 FFN 也只处理本地行。最后恢复采样位置，不能把每请求一次的 LM Head 也除以 PCP。
- **SGLang DeepSeek**：按 [CP 输入切分](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/layers/cp/utils.py#L342-L373) 和 [MLA 投影分组](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/models/deepseek_v2.py#L2484-L2617) 建模。`Q_A`、`KV_A` 始终复制，`Q_B`、吸收 K/V 的两个矩阵和 O 按 `attn_tp` 切分。V4 的多头 Q 和分组 O 也用该组。RoPE、索引器、O 和残差保留本地查询行，只有注意力所需的 K/V 恢复全长。
- **FFN 边界**：SGLang 的普通 TP FFN 需要全组处理相同的 token。模拟器采用 [gather / take_back 路径](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/layers/layer_boundary/contracts.py#L225-L235)：本地归约和归一化后 `pcp_ffn_gather`，FFN 归约后取回本地行。EP MoE 用 dispatch/combine 分发和恢复，跳过该次 gather；同一模型中的稠密前缀仍需收集。最后的 `pcp_hidden_gather` 只在采样边界执行一次。后端融合归约、分块交错与填充策略可能改变实际流量。

这也解释了为什么只改 Attention 的 Shape 不够：SGLang 固定 TP4，从 PCP1 改成 PCP2 时，`Q_B` 的输入行减半、权重行翻倍，均分情况下 Prefill GEMM 的 FLOPs 不变，但每卡权重及其 Scale 增大；复制的 `Q_A` 权重不变，计算量减半。普通 Decode 不切当前查询，仍读取已驻留的投影分片。这里不模拟可选的 [Decode 临时重切权重](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/layers/cp/cp_decode_attn_tp.py#L25-L62) 或 DCP 复制 Q 投影优化。

### 1.5 建图和模拟如何使用阶段头数？

[AttentionLayer](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/attention.py) 和无图的[解析模型](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/base.py) 都从**全局** Q 头数调用 `ParallelConfig.attention_heads_for`，不是先除 TP 再除一次逻辑并行度。

| 计算位置 | 每卡头数 | 128 个 Q 头、TP8、PCP1、DCP4 |
|---|---|---:|
| Q 投影（两个阶段） | `H_Q // attention_tp_size` | 16 |
| Prefill Attention（含稀疏 Attention） | `H_Q // attention_tp_size` | 16 |
| Decode Attention | `H_Q // decode_head_parallel_size` | 64 |
| 恢复到输出投影前 | `H_Q // attention_tp_size` | 16 |

[阶段图](../layer/graph.md) 在需要时显式转换 Q 和局部输出布局。[阶段计时](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/timing.py) 直接消费本阶段形状，不再乘扩头倍数；[模型级计算](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/compute.py) 也不通过 `attention_coef` 补偿头数。普通 FFN 仍按模型 TP 切分；注意力投影和 KV 头按 Attention TP 分布，Decode 历史长度按 DCP 向上取整分片。稀疏索引器的 `index_n_heads` 独立于主 Attention 的 Q 头数。

[层内通信拓扑](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/context.py) 采用分阶段近似。vLLM Prefill 只由 PCP 切当前查询行；MLA K 和 Indexer K 都先完成各自的 `concat(nope, rope)`，再对 concat 结果做一次直接 AllGather。不在 Prefill 插入 DCP 缓存或索引 Gather。独立 DCP 的索引器和主 Attention 通信只在 Decode 按需计费。该口径不等同于所有真实后端的混合批次实现。

在上述独立 DCP 算例中，计算头数扩大 4 倍，历史长度缩小 4 倍，二者抵消。每卡缓存则从 `61 × 32768 × (512 + 64) × 2` 字节降为四分之一。**容量减少 75% 不等于 TPOT 降低 75%**：还要计入权重读取、投影、FFN 和新增的通信。若 KV 读取不是瓶颈，DCP 甚至可能增加步时。

该算例不直接适用于稀疏 Top-K、PCP+DCP 组合或复制 Q 投影的路径。真实框架还可使用 All-to-All 合并输出与 LSE，或在 MLA 中复制 Q 投影以额外计算换取更少通信。模拟器主要按显式收集与归约估算，不逐一模拟后端融合、缓存页粒度和交错布局。

## 2. 三个可复现的检查

```bash
llmsim profile -c examples/analyze_parallel.yaml -o out/parallel/sp --expand
llmsim profile -c examples/analyze_cp.yaml -o out/parallel/cp
llmsim profile -c examples/search.yaml -o out/parallel/pp
```

### SP：看局部布局是否恢复

[Qwen 示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_parallel.yaml) 使用 TP4 × DP2，共 8 卡。Prefill 最多 4 个请求 × 2048 token，匹配的归一化区间会将 8192 个 token 展平后切为每卡 2048 个。Decode 每副本 50 条序列，低于 `sp_min_tokens=128`，不触发 SP。

SP 由[模型层的 SequenceLayout](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/sequence.py)处理。模型先在本阶段的 TP/PCP 图上推形状，再按本次 `batch × 本地序长` 检查阈值和整除条件。只有组宽匹配、调用次数相同、归约结果仅由紧邻 Norm 消费的三维激活才会改写。不能整分、存在其他消费者或中间隔着 PP 边界时保留原图。SGLang 的 Decode 不开启 SP。

以示例的首个 Prefill 块为例：

```text
[4,2048,3584] → ReduceScatter → [1,2048,3584]
             → 局部 Norm     → [1,2048,3584]
             → AllGather     → [4,2048,3584]
```

先展平 `B×S` 切分，最后恢复进入区间时的 `B,S`，包括 vLLM PCP 的本地序长。Decode 若满足条件，可在 `S=1` 时切分批量。只有主激活参与两次通信；`sp_residual_layout` 表示残差局部分片与逻辑全长布局的视图转换，沿用不单独计通信和 HBM 的估算假设，不表示已验证框架实际不需搬运。Norm 权重、普通 GEMM 和持久 KV 不再切一次。

`model.json`、`graph.json` 和 `graph.dot` 可直接查看该区间，不需要先运行 `profile`。Excel 的 `SP` 是配置组宽，`算子 SP` 读取模型算子的实际 `sp_size`，不是在报表中再次替换算子。Prefill 分块、尾块与 Decode 各自选取布局。

### PCP 与 DCP：看数据依赖，不只数 AllGather

[DeepSeek V3.2 示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_cp.yaml) 的参数片段为：

```yaml
framework:
  name: vllm
  parallel: {tp_size: 4, pcp_size: 4, dcp_size: 4}
```

此例占用 16 卡，不是 64 卡。输入 2048 时，均匀 Prefill 分片后普通算子每请求看到 512 个 token。非整齐输入按双向切块的最忙 rank 补齐；组合模式的短请求可能复制。`本块全局序长` 与 `本地序长` 不必严格成整数倍。

- `CP 模式` 表示阶段主要切分方式：Prefill 为 `pcp`，Decode 为 `dcp`，对应轴关闭为 `none`。跨阶段缓存读写仍可能使用另一组通信。
- Prefill 只在索引器打分前收集 PCP 索引 K；Indexer K 和 Attention MLA K 都先完成 `concat(nope, rope)`，再由 PCP Gather 直接消费 concat 输出，不额外插入 `context_payload`，也不再执行 DCP 缓存读回或部分注意力归约。
- 局部 Decode 打分后收集 Top-K 候选；需要时才收集 Q。Attention **之后**收集 LSE，独立 DCP 接 ReduceScatter，组合路径接 AllReduce。DCP=PCP 时不额外收集 Q。
- 采样前 PCP 隐藏状态恢复仅在末段每次 forward 计一次，不乘 Transformer 层数，也不替代词表 AllGather。可对照 [vLLM v0.31.0 的采样恢复逻辑](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/gpu/pcp_manager.py#L750-L804)和 [DeepSeek V3.2 的注意力实现](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/attention.py#L463-L614)。

[层实现](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/context.py) 根据阶段选择下列 14 种真实通信节点。每种都复用通信算子的形状、组宽和链路公式，不再构造图外 `Transfer`。不是每种模型或每次调用都会使用全部节点。

| 数据边界 | `op_type` |
|---|---|
| PCP 索引与 KV | `pcp_index_k_gather`、`pcp_kv_gather`、`pcp_k_rope_gather` |
| PCP 普通 FFN 与末端采样 | `pcp_ffn_gather`、`pcp_hidden_gather` |
| DCP Decode 候选 | `dcp_topk_gather` |
| DCP Decode 查询、归一化与局部输出 | `dcp_q_gather`、`dcp_lse_gather`、`dcp_output_merge`、`dcp_output_scatter` |

`context_payload` 只标出 DCP/Top-K 等需要打包或形状转换的链路，PCP Gather 直接连接生产者；`context_kv_layout` 标出算子可见的有效缓存，`context_topk_merge` 恢复候选输出。它们是零独立搬运成本的逻辑视图，并非实测零开销。验证时沿张量的生产者和消费者追踪，不能要求通信节点与 Attention 在列表里紧邻。

### PP：区分算子工作量和关键路径

[搜索示例的基线](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml) 用 TP2 × PP2，输入 4096，分 4 个 1024-token 块。复制配置，将 `framework.chunked_prefill.pp_overlap` 从 `true` 改为 `false`，保持其他字段不变，比较表尾的 `串行设备 ms`、`PP 重叠节省 ms` 和 TTFT。

每个 stage 内按顺序执行。一次传输要等发送端完成计算且接收端可用，传输期间占用两端；同一边界 E2E 只计一次。各段持有的逻辑层数用商余分配，前几段可能多一层。对 M 块、P 段、等长段耗时 C、忽略传输时，流水线耗时为 `(P + M − 1) × C`，串行为 `P × M × C`。实际按各块真实 KV、尾块和通信递推。只有一段或一块时没有重叠收益。

## 3. PD 分离部署：如何分配 Prefill 和 Decode 实例？

**PD 分离按请求的处理阶段分配设备，PP 按模型层切分，DP 则复制完整实例。** 部署时，同一组实例既处理输入又逐步生成输出。PD 分离时，Prefill（P）池处理输入并构建 KV Cache，再把 KV Cache 交给 Decode（D）池继续生成。两池可以分别选择 TP、PP 和实例数，但需要额外承担跨池传输时间。

| 实例池 | 主要工作 | 配置时重点看什么 |
|---|---|---|
| Prefill | 批量处理输入 token | 输入长度（ISL）、有效 Batch、分块与 PP 重叠后的整批服务时间 |
| Decode | 读取历史 KV，逐步生成输出 | 输出长度（OSL）、活跃序列数、单步延迟（TPOT）与 KV 容量 |

### 3.1 配比规则

依据 [PD 分离部署实例配比算法：公式推导、有限并发修正与整数方案选择](pd-instance-ratio-zh.md)，两池应尽量匹配每秒能完成的**请求数**，而不是直接比较输入和输出 token 吞吐。设单个实例的处理能力分别为 $\mu_P$、$\mu_D$，则：

$$
N_P\mu_P\approx N_D\mu_D
\quad\Longrightarrow\quad
\frac{N_P}{N_D}\approx\frac{\mu_D}{\mu_P}
=\frac{B_D\times\mathrm{TTFT}_P}{B_P\times\mathrm{OSL}\times\mathrm{TPOT}_D}
$$

$B_P$、$B_D$ 是各池每实例的有效平均 Batch。$\mathrm{TTFT}_P$ 取单个 P 实例处理完整输入批次的时间，不含排队和跨池传输；它已经反映了 ISL 的影响。两项时间使用相同单位。本项目按 D 池承担 OSL 个输出 token 估算。

`target_p_per_d` 是每个 D 实例理论上需要的 P 实例数，`pd_ratio` 是搜索选中的整数实例比，`pd_rank_ratio` 才是物理卡数比。例如 3 个 TP2 的 P 实例和 1 个 TP1 的 D 实例（均为 PP1、PCP1），实例比是 **3:1**，卡数比是 **6:1**，共需 7 张卡。

### 3.2 搜索并检查瓶颈

在项目根目录运行[搜索示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml)，仅比较分离部署：

```bash
llmsim search -c examples/search.yaml --mode disaggregated -o out/parallel/pd
```

查看 `out/parallel/pd/search.json` 的 `recommendations.disaggregated.max_tps`。先看 `bottleneck`：若为 `kv_link`，应优先检查跨池带宽和 KV 传输量。否则，`pd_balance_ratio` 小于 1 表示 P 供给不足，大于 1 表示 D 处理能力不足。改变实例数会改变有效 Batch，需重算各候选的吞吐和延迟，不能只把理论配比四舍五入。

更多用法：[自动部署搜索](../search/README.md) · [从推荐方案生成命令](../search/deploy.md)。

## 4. 常见组合限制

以下是模拟器的配置校验范围。通过校验不等于所有版本、设备和注意力后端都支持该组合。

- **配置迁移**：并行参数只接受 `framework.parallel` 子块。原 `cp_size: 4, cp_mode: dcp` 改为 `dcp_size: 4`；只开 PCP 则填 `pcp_size`。需要同时启用时明确写两个字段。
- **独立 DCP**：PCP=1 时必须满足 `TP % DCP == 0`。DCP=1 表示关闭；DCP>1 时还需检查模型的头分布，不能只看卡数。
- **vLLM 组合模式**：本项目将 PCP 限定为兼容 MLA。PCP>1 时，`DCP ∈ {1, PCP, TP × PCP}`；同时开启两者要求兼容的稀疏 MLA。
- **SGLang**：本项目要求 `TP % PCP == 0`，不模拟独立的 Attention DP，不允许 PCP 同时开启 DCP 或 SP。LayerNorm SP 只在 Prefill 生效。[Qwen2](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/models/qwen2.py#L175-L216) 和 [Llama](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/models/llama.py#L189-L224) 的普通 TP 实现不能套用 DeepSeek 的 `attn_tp` 规则，配置校验会拒绝这两个 `model_type` 的 SGLang PCP；通用模板的其余 PCP 结果是算法估算，不保证框架可部署。这里描述的是模拟器边界，不是对所有 SGLang 版本的限制声明。

### 为什么 GQA/MQA 的 DCP 不能任意增大？

标准 GQA/MQA 的独立 DCP 利用 TP 产生的**同一 KV 头的冗余副本**。若每张卡持有不同的 KV 头，直接按 token 切分会让对应 Q 头缺少历史数据。设 KV 头数为 $H_{KV}$，Q 头数为 $H_Q$。在本项目中，`DCP > 1` 时，除了 Q 头数能被 TP 整除，还需要：

- `TP % H_KV == 0`，每个 KV 头有 `TP / H_KV` 个副本；
- `DCP ≤ TP / H_KV`，且每个 KV 头对应的 Q 头数 `H_Q / H_KV` 能被 DCP 整除。

例如 $H_Q=64$、$H_{KV}=8$ 时，仅从上述切分条件看：

| TP | 同一 KV 头的副本数 | 可选 DCP（含关闭） |
|---:|---:|---|
| 8 | 1 | 1 |
| 16 | 2 | 1、2 |
| 32 | 4 | 1、2、4 |
| 64 | 8 | 1、2、4、8 |

[Qwen2.5 示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_parallel.yaml) 的 TP4、KV 头数 4 没有冗余副本，因此不能直接开启 DCP4。MLA 的压缩 KV 在 TP 间共享，不能照搬普通 GQA 的 KV 头副本上限。

框架依据：[vLLM v0.31.0 并行组校验](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/config/parallel.py#L564-L577) · [vLLM GQA/MQA 校验](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/config/model.py#L1523-L1552) · [SGLang Attention TP 与 DCP 定义](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/arg_groups/fields/parallel.py#L390-L411) · [SGLang 通信后端与 Q 投影选项](https://github.com/sgl-project/sglang/blob/master/python/sglang/srt/arg_groups/fields/parallel.py#L132-L155)。

实现入口：[并行校验](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/parallel.py) · [SP](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/sequence.py) · [CP](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/context.py) · [PP](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/pipeline.py)。

```bash
pytest -q tests/test_sim_config.py tests/test_pipeline.py tests/test_comm_operators.py tests/test_profile.py
```
