# MoE 建模：从路由任务到专家权重读取量

[功能索引](../README.md) · [并行与共享专家池](../parallel/README.md) · [显存与量化](memory-quantization.md) · [算子报表](../profile/README.md)

**同一个专家接收 10 个 token，要做 10 份计算，但不一定要从 HBM 读取 10 遍权重。** 本模型按一次专家 GEMM 内命中的不同专家数估算权重读取，按任务数估算计算量，按本卡全部专家槽位估算常驻容量。三者不能互换。

[课堂练习](../../training/principles.md)用 5 条请求手算共享专家池命中。只改硬件文件的 `hbm_utilization` 时，应改变带宽下限而不是命中期望、有效专家对或 `memory.weights_gb`。

## 1. 先看一个可复现实验

从仓库根目录运行，[示例配置](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_shared_ep.yaml) 使用本地 DeepSeek V3 配置，不下载权重。

```bash
export HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1
OUT=$(mktemp -d)
uv run --locked --extra dev llmsim analyze -c examples/analyze_shared_ep.yaml -o "$OUT"
uv run --locked --extra dev llmsim profile -c examples/analyze_shared_ep.yaml -o "$OUT"
printf '报告目录：%s\n' "$OUT"
```

- `report.json`：`memory.weights_gb` 是单卡常驻量，不随这一步的专家命中数减少。
- `graph.json`：查 `dispatch`、`moe_gateup`、`moe_down` 和 `combine` 的 `attrs`。所有有图场景均导出首个 Prefill 批次的首块，不是 Decode。
- `profile.xlsx` → `算子明细`：按阶段筛选 `moe_gateup`、`moe_down`。**任务数、命中专家数均为单次调用的每卡值；专家权重读取字节已经乘过调用次数，且已包含在 HBM 字节中。** 只求专家权重读取时，汇总这两类 GEMM 的 `专家权重读取字节`，不要再加到 `HBM 字节` 上。

示例为 TP2、DP4、EP8。Decode 有 5 条请求，按 `[2, 1, 1, 1]` 分配给 4 个 DP。单个专家池实际收到 5 个 token，而非本地最大批量 `2 × 4 = 8`。每个 token 选择 8 个路由专家，另加 1 个融合共享专家。

| 每卡单次调用 | Prefill | Decode |
|---|---:|---:|
| 全池原始 token 数 | 128 × 128 = 16,384 | 5 |
| 有效 Token-Expert 对数 | 18,432 | 5.625 |
| 打包容量（行） | 18,432 | 6 |
| 常驻专家槽位 | 33 | 33 |
| 预计命中路由专家数 | 32 | 4.697114 |
| 预计命中共享专家数 | 0.125 | 0.125 |
| 预计命中专家总数 | 32.125 | 4.822114 |
| GateUp 权重与 Scale 读取 | 943.424 MB | 141.612 MB |
| Down 权重与 Scale 读取 | 471.712 MB | 70.806 MB |

**为什么命中数可以是小数？** 这些数字是均匀路由下所有 EP rank 的平均期望，不是单张卡上观测到的物理专家数。257 个专家平均分给 8 卡，每卡按 `ceil(257/8)=33` 个槽位预留。即使长序列让全池所有专家均命中，每卡平均仍只有 `257/8=32.125` 个有效专家。补齐槽位不会产生权重读取。

## 2. 一次 MoE 前向的数据流

设 `B` 是本地批量，`S` 是当前布局下的序长，`H` 是隐藏宽度，`I` 是本地专家中间宽度，`K` 是已包含融合共享专家的选择数。

| 算子 | 输入及输出 | 建模职责 |
|---|---|---|
| Router / TopK | 路由索引和权重 `[B,S,K]` | 决定专家选择数量。EP=1 时统计绑定到本地 `topk_ids`。 |
| Unsqueeze / Expand | `[B,S,H] → [B,S,K,H]` | 只在上游显式展开一次 K。 |
| Dispatch（EP>1） | `[B,S,K,H] → [M_alloc,H]` | 分发任务，统计绑定到打包输出；保留原始索引以便回聚。 |
| GateUp | `[...,H] × W13 → [...,2I]` | 读取命中的 W13，保留前导维。 |
| SiLU + Mul | `[...,2I] → [...,I]` | 不改变专家归属。 |
| Down | `[...,I] × W2 → [...,H]` | 读取同一批命中专家的 W2。 |
| Combine（EP>1） | `[M_alloc,H] → [B,S,K,H]` | 按原始索引恢复布局，去掉打包补齐。 |
| MoE Reduce | `[B,S,K,H] → [B,S,H]` | 按路由权重归约 K。 |

无 EP 时省略 Dispatch/Combine，专家 GEMM 直接消费四维展开张量；TP 已切分专家中间维。EP 开启时切分专家轴，不再把同一权重除以 TP。量化和普通 GroupMatmul 都使用 `[...,K_in] → [...,N]`，不能因为输入恰好是三维就再插入 TopK。

[ExpertLoad](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/expert_load.py) 是不可变的单次路由统计。阶段图按本次输入重算，GateUp 和 Down 通过 `expert_source` 关联同一份统计；不同层、分块、Prefill 和 Decode 不能跨调用复用命中集合。`graph.json` 中两个 GEMM 的 `active_experts` 应一致，但权重矩阵大小通常不同。

## 3. 从专家池请求数计算命中期望

符号：`E` 为路由专家总数，`R` 为每个 token 选出的不同路由专家数，`F` 为与本层融合的共享专家数，`P` 为 EP 组宽，`T` 为当前调用参与路由的原始 token 数。`K = R + F`。**多个 DP 共享同一专家池**描述设备分组；**共享专家**指每个 token 必走的专家。二者是不同概念。

### 3.1 Token 数从哪里来

- `EP=1`：取本地 TopK 索引的 `B × S`，即便没有 Dispatch，未命中的专家也不计权重读取。
- `EP=world_size`：单个 DP 副本内部的专家池，只收本副本的请求。
- `EP=world_size × DP`：跨 DP 共享。调度按阶段分别取 `pool_batch = min(阶段总请求数, 本地批量 × DP)`。只在调度层统计全池在途请求，不在 GEMM 中再乘 DP。
- EP 下 `T = pool_batch × 本次全局有效查询宽度`。Decode 每条序列只算本步的新 token，不把历史 KV 长度当作路由量。PCP Prefill 沿用最长分片的执行量估算；补齐行可以占用计算和缓冲区，但不增加独立路由选择。分块 Prefill 各块分别估算，再按调用次数累计。

### 3.2 路由专家去重

对每个 token，假设从 E 个专家中等概率、无放回选 R 个；不同 token 的选择相互独立。单个专家一次不被选中的概率是 `1−R/E`，连续 T 次都不被选中的概率为 `(1−R/E)^T`。用期望的线性性得到：

```text
全池命中路由专家数 = E × [1 − (1 − R/E)^T]
每卡命中路由专家数 = 全池命中路由专家数 / P
每卡命中共享专家数 = (T > 0 时为 F，否则为 0) / P
active_experts     = 每卡命中路由专家数 + 每卡命中共享专家数
resident_experts   = ceil((E + F) / P)
weight_read_ratio  = active_experts / resident_experts
```

`专家命中率 %` 对应最后一行，分母包含本地补齐槽位，不是 GPU 缓存命中率。实现对 `T=0`、`R=0` 和 `R=E` 单独处理，其余情况使用 `-expm1(T × log1p(-R/E))`。例：8 选 2，两个 token 产生 4 个任务，预计只命中 `8 × (1−0.75²)=3.5` 个不同路由专家。不能直接用 `min(任务数, 专家数)`，也不能把共享专家并入随机抽样。

### 3.3 为什么不是用命中专家数计算 FLOPs

一个专家处理多个 token 时可以复用权重，但每个 token 都要做乘加。无 PCP 补齐时 `M = effective_pairs = T × K / P`；有补齐时以 Dispatch 给出的执行任务数为准。`allocated_pairs = ceil(M)`。

```text
GateUp FLOPs = 2 × M × H × 2I
Down FLOPs   = 2 × M × I × H
```

打包后的激活和 Scale 按整数 Tensor Shape 分配；Dispatch/Combine 的链路流量按有效任务对数估算，不能按命中去重后的专家数打折。

## 4. HBM 字节、带宽下限和显存容量

[GroupMatmulOperator](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/matrix_operator.py) 对每次调用采用以下理想复用假设：命中专家的本地权重从 HBM 读取一次。若 B 是 `[E_local,K_in,N]` 或它的转置布局，`B 读取字节 = active_experts × K_in × N × 权重元素字节`。没有命中统计的独立算子保留全量读取行为。

| 输入 | 普通 GEMM 下标 | 量化 GEMM 下标 | 读取规则 |
|---|---:|---:|---|
| A / 量化激活 | 0 | 0 | 完整输入 Shape |
| 激活 Scale | — | 1 | 完整输入 Shape，不按专家命中折扣 |
| B / 量化权重 | 1 | 2 | 按不同命中专家数 |
| 权重 Scale | — | 3 | 有独立专家轴时按命中数；全局或共享 Scale 全读 |
| `topk_ids` | 2 | 4 | 按图中的索引 Shape 和 dtype |

还需计入完整输出写回。`专家权重读取字节` 是 B 和权重 Scale 的合计，`HBM 字节` 还包括其他输入、输出；每次调用的 HBM 总量取整到字节。以示例的 GateUp 为例，单个专家为 FP8 `[7168,4096]` 和 FP32 Scale `[56,32]`，每个命中专家读 `7168 × 4096 + 56 × 32 × 4 = 29,367,296 B`。Decode 单层预计读 `4.822114 × 29,367,296 ≈ 141.612 MB`。58 层 GateUp 和 Down 合计约 **12.320 GB/卡/步**，不是整模型的 HBM 总量。

- **容量**：`local_weight_bytes()` 仍包含所有常驻权重和 Scale，不能用 `active_experts` 减少 `weights_gb`，也不能把未命中的专家从部署容量检查中去掉。
- **模型级 Decode 带宽下限**：无逐算子计时时，`active_weight_bytes()` 仅扣除未读取的专家部分。图模型按实际 W13/W2 在组件内的参数份额折算；解析模型按全池读取比例和专家切分度折算，不额外引入整数槽位。稠密部分沿用原口径。
- **逐算子路径**：`analyze`、`profile` 和 `search` 的图模型计时采用节点本身的 HBM 流量，不再叠加全权重带宽下限。单算子时间仍由计算、HBM、互联三者取大。减少权重读取不代表整步耗时等比例减少。

## 5. 适用边界和回归

这是静态估算，不读取真实 `topk_ids`。普通、分组或哈希路由目前都采用均匀近似；未模拟专家热点、冗余放置、专家间负载倾斜、跨步缓存、Tile 重载或最慢 rank。`F/P` 是融合共享专家随 EP 分布的平均值，不等同于每卡复制共享专家。若以后接入实际路由直方图，应在路由统计层用 `sum(count > 0)` 统计不同专家数，用 `sum(count)` 统计任务数，不能在 GEMM 内根据输入维数重新猜测。

主要入口：[MoE 层](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/moe.py) · [阶段图](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/ir.py) · [权重读取下限](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/base.py) · [Profile](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/profile/report.py)。

```bash
HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1 uv run --locked --extra dev pytest -q \
  tests/test_expert_load.py tests/test_quant_ops.py tests/test_deepseek_layers.py tests/test_profile.py
```
