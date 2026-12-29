# PD 分离部署：用 Batch、ISL、OSL、TTFT 和 TPOT 计算实例配比

**配比目标是让 Prefill 和 Decode 每秒能完成的请求数接近，而不是让两边的 token 吞吐相等。** 对同一类请求，采用本项目的计时口径，连续目标实例比为：

$$
\boxed{\frac{N_P}{N_D}\approx
\frac{B_D}{B_P}\cdot
\frac{\mathrm{TTFT}_P(B_P,\mathrm{ISL})}
{\mathrm{OSL}\cdot\mathrm{TPOT}_D(B_D,\mathrm{ISL},\mathrm{OSL})}}
$$

这里 $N_P/N_D$ 表示**每个 Decode 实例应配多少个 Prefill 实例**。例如结果为 3.21，表示先考察 3:1 附近的配置，再按卡数、延迟和链路约束比较整数方案。它不是固定的行业经验值，也不是显卡数量比。

[课堂复现实验](../../training/deployment.md)：只把 `search.kv_bandwidth_gbps` 从 50 改为 5 GB/s，比较总体推荐和分离瓶颈。不要调整 `hardware.interconnect_bw_gbps` 来模拟池间交接。

## 1. 公式使用哪些数据？

| 符号 | 单位 | 含义与取值 |
|---|---|---|
| $N_P,N_D$ | 实例 | P、D 池的独立副本数。一个实例内部可以使用多张卡做 TP、PP 或 PCP。 |
| $B_P$ | 请求/批/实例 | 每个 P 实例一批实际完成的平均请求数。不是输入 token 总数，也不是 chunk 数。 |
| $B_D$ | 活跃序列/步/实例 | 每个 D 实例每步实际推进的平均序列数。不是 `max_num_seqs` 配置上限。 |
| ISL | token/请求 | Input Sequence Length，输入长度。P 侧决定要处理多少输入，D 侧决定生成开始时的上下文。 |
| OSL | token/请求 | Output Sequence Length，输出长度。本项目搜索按 D 侧承担 OSL 个输出 token 估算。 |
| $\mathrm{TTFT}_P$ | ms/批 | 单个 P 实例完成一批完整输入的服务时间，含所有 chunk 以及实例内部通信，不含等待其他批次或跨池传输。对应 `prefill.prefill_ms`。 |
| $\mathrm{TPOT}_D$ | ms/步 | D 实例在指定 Batch 和上下文下，每条活跃序列推进一个有效输出 token 的平均时间。对应 `decode.tpot_ms`，**不再除以 Batch**。 |

**不要把 SLA 上限代入容量公式。** `max_ttft_ms`、`max_tpot_ms` 是筛选条件；应代入候选配置在目标负载下的测量值或模拟值。搜索结果顶层的 `ttft_ms` 还包含多批次和 KV 交接预算，不能替代 `prefill.prefill_ms`。

## 2. 从每秒请求数推导实例比

设单个 P 实例每秒可处理 $\mu_P$ 个请求，单个 D 实例每秒可处理 $\mu_D$ 个请求。若每个请求依次经过 P 和 D 两个阶段，不希望其中一侧长期排队或空闲，则理想平衡条件为：

$$
N_P\mu_P\approx N_D\mu_D
$$

### 2.1 从 token 吞吐换算为请求吞吐

一个 P 批次包含 $B_P\times\mathrm{ISL}$ 个输入 token。一个 D 步骤为 $B_D$ 条活跃序列各生成一个 token。时间以毫秒表示，换算为每秒时乘 1000：

$$
\mathrm{TPS}_{P,\mathrm{in}}=\frac{1000 B_P\,\mathrm{ISL}}{\mathrm{TTFT}_P},
\qquad
\mathrm{TPS}_{D,\mathrm{out}}=\frac{1000 B_D}{\mathrm{TPOT}_D}
$$

每个请求要消耗 ISL 个输入 token、OSL 个输出 token，因此：

$$
\mu_P=\frac{\mathrm{TPS}_{P,\mathrm{in}}}{\mathrm{ISL}}
=\frac{1000B_P}{\mathrm{TTFT}_P},
\qquad
\mu_D=\frac{\mathrm{TPS}_{D,\mathrm{out}}}{\mathrm{OSL}}
=\frac{1000B_D}{\mathrm{OSL}\cdot\mathrm{TPOT}_D}
$$

### 2.2 两种等价的配比公式

**有两侧 token 吞吐时**，直接按输入、输出长度换算：

$$
\boxed{\frac{N_P}{N_D}\approx
\frac{\mathrm{ISL}}{\mathrm{OSL}}\cdot
\frac{\mathrm{TPS}_{D,\mathrm{out}}}{\mathrm{TPS}_{P,\mathrm{in}}}}
$$

**有 Batch 和延迟时**，代入上式，消去 1000 和显式的 ISL：

$$
N_P\frac{B_P}{\mathrm{TTFT}_P}
\approx N_D\frac{B_D}{\mathrm{OSL}\cdot\mathrm{TPOT}_D}
\quad\Longrightarrow\quad
\boxed{N_P:N_D\approx
(B_D\cdot\mathrm{TTFT}_P):(B_P\cdot\mathrm{OSL}\cdot\mathrm{TPOT}_D)}
$$

**为什么第二个式子里没有显式的 ISL？** 因为 TTFT 已经是处理完整输入的时间。用输入 TPS 除以每请求 ISL 时，显式长度项抵消；再乘一次 ISL 会重复计量。ISL 仍会改变以下三项：

- **Prefill**：更长的输入会改变分块数、有效 Batch、Attention 工作量及 PP 重叠后的 TTFT。
- **Decode**：没有额外系统提示时，模拟器按 $\mathrm{ISL}+\lfloor\mathrm{OSL}/2\rfloor$ 估算平均上下文长度。KV 读取量会影响 TPOT。
- **跨池传输**：一般情况下，需要交接的逻辑 KV 字节数随输入长度增长。

例如 ISL 从 4096 增至 8192，应重测或重新估算两阶段的 Batch、TTFT 和 TPOT，不能直接将 P:D 翻倍。

## 3. 有限并发时，Batch 应该怎么取？

若有 $C_P,C_D$ 个全局请求，单实例模拟批量分别为 $b_P,b_D$，则搜索器采用的**每实例有效平均 Batch** 为：

$$
B_P=\frac{\min(C_P,N_P b_P)}{N_P},
\qquad B_D=\frac{\min(C_D,N_D b_D)}{N_D}
$$

单实例耗时按最忙副本的整数批量 $b_P,b_D$ 估算，池的总工作量不能超过实际请求数。比如 8 个请求分配给 3 个 P 实例，分布为 3、3、2。取 `prefill_batch=3` 估计批次时间，但配比公式应代入 $B_P=8/3$。如果使用 3，就会按 9 个请求高估 P 池能力。

如果已有 `search.json`，也可以直接用池级请求吞吐复核，其中rqs(Requests Per Second（每秒 Prefill 请求数）),**池级吞吐不要再次乘实例数**：

$$
\texttt{target\_p\_per\_d}=
\frac{\text{decode.decode\_rps}/N_D}{\text{prefill.prefill\_rps}/N_P}
$$

## 4. 如何判断当前配置是否平衡？

### 4.1 `target_p_per_d` 的物理意义

**要让一个 Decode 实例持续按其处理能力生成输出，理论上需要多少个 Prefill 实例为它提供已完成预填充的请求？** `target_p_per_d` 就是这个数量。它假设请求充足、KV 传输不构成瓶颈，并以当前模型、硬件、并行配置、Batch、ISL 和 OSL 为计算条件。

设单个 P 实例每秒能完成 $\mu_P$ 个请求的预填充，单个 D 实例每秒能完成 $\mu_D$ 个请求的解码。稳态下，D 每完成一个请求，就需要 P 补充一个新请求。因此，若用 $r$ 个 P 实例供给一个 D 实例，平衡条件为 $r\mu_P=\mu_D$：

$$
\boxed{r=\texttt{target\_p\_per\_d}=\frac{\mu_D}{\mu_P}
=\frac{B_D\,\mathrm{TTFT}_P}{B_P\,\mathrm{OSL}\,\mathrm{TPOT}_D}}
$$

分子和分母的单位都是请求/s，因此结果是**无量纲的连续比值**，不要求为整数。

| `target_p_per_d` | 理论 P:D 实例比 | 如何理解 |
|---:|---:|---|
| 0.25 | 1:4 | 一个 P 实例可以供给四个 D 实例。 |
| 1 | 1:1 | 单个 P 和单个 D 每秒能处理的请求数相同。 |
| 2 | 2:1 | 需要两个 P 实例才能供给一个 D 实例。 |
| 3.2 | 16:5 | 平均每个 D 需要 3.2 个 P；若单实例能力不变，16 个 P 可匹配 5 个 D。 |

**目标比描述单实例能力的相对大小，不直接判断当前部署的瓶颈。** 例如目标为 2 时，实际部署 1:1 会使 P 供给不足，而部署 3:1 则会使 D 处理不过来。判断哪侧受限，需要把实际实例比与目标比比较，再检查 KV 链路。改变实例数可能改变每实例 Batch，因此应按新负载重新计算目标比，不能把它当成固定的 GPU 卡数比。

### 4.2 比较实际实例比和目标实例比

`search.json` 的每个分离部署推荐都给出以下字段。合部署共用同一池，这些分离诊断字段为 `null`，不能解读为 1:1。

| 字段 | 含义 | 计算方式 |
|---|---|---|
| `pd_ratio` | 实际 P:D 实例数之比，约分为字符串 | $N_P:N_D$ |
| `actual_p_per_d` | 实际每个 D 实例配多少个 P 实例 | $N_P/N_D$ |
| `target_p_per_d` | 当前负载点，理论上每个 D 实例需要多少个 P 实例 | $\mu_D/\mu_P$ |
| `pd_rank_ratio` | 实际 P:D 物理卡数比，约分为字符串 | $(N_Pg_P):(N_Dg_D)$ |
| `target_p_ranks_per_d_rank` | 理论上每张 D 卡对应的 P 卡数，$g_P,g_D$ 为各自单实例卡数 | $(\mu_D/\mu_P)\times(g_P/g_D)$ |

设 P、D 两池的处理能力为 $R_P=N_P\mu_P$ 和 $R_D=N_D\mu_D$，单位均为请求/s。**PD 供需比** `pd_balance_ratio` 是 P 能提供的请求速率与 D 能接收的请求速率之比：

$$
\boxed{\beta=\frac{R_P}{R_D}
=\frac{\texttt{actual\_p\_per\_d}}{\texttt{target\_p\_per\_d}}
=\frac{N_P B_P\,\mathrm{OSL}\,\mathrm{TPOT}_D}{N_D B_D\,\mathrm{TTFT}_P}}
$$

| 供需比 | 两池之间的关系 | KV 链路不受限时的调整方向 |
|---|---|---|
| $\beta<1$ | P 供给不足，例如 0.8 表示 P 只能供给 D 容量的 80% | 增强 P 能力，或检查 D 是否配置过多 |
| $\beta=1$ | 两池处理能力相等 | 检查 KV 链路和延迟约束，不必为配比单独扩容 |
| $\beta>1$ | D 消费能力不足，例如 1.2 表示 P 的能力比 D 高 20% | 增强 D 能力，或检查 P 是否配置过多 |

$\beta$ 是有方向的比值，可以超过 1，不是越大越好。它不包含 KV 链路，也不保证一个更接近 1 的配置就有更高的 TPS。搜索器仍按原有五个目标排序，不将供需比作为额外的硬约束。

### 4.3 检查链路和服务能力利用率

推荐项顶层的 `prefill_rps`、`decode_rps`、`kv_transfer_rps` 分别为 $R_P$、$R_D$、$R_K=1000/t_{KV}$，都是**整个池或共享链路的能力**，不是单个实例的 RPS。`rps` 是三者共同可达的稳态请求速率：

$$
R=\min(R_P,R_D,R_K)
$$

| 字段 | 公式 | 含义 |
|---|---|---|
| `prefill_capacity_utilization` | $U_P=R/R_P$ | P 池可用于端到端服务的容量比例 |
| `decode_capacity_utilization` | $U_D=R/R_D$ | D 池可用于端到端服务的容量比例 |
| `kv_transfer_capacity_utilization` | $U_K=R/R_K$ | KV 链路可用于端到端服务的容量比例 |
| `bottleneck` | 取最小容量的环节 | `prefill`、`decode` 或 `kv_link`；容量相同时按此顺序返回首项 |

当 KV 不限速时，$U_P=\min(1,1/\beta)$，$U_D=\min(1,\beta)$。若链路更慢，两池的利用率可能都低于 100%。例如 P、D 各能处理 100 请求/s，KV 只能传 25 请求/s，此时 $\beta=1$，但 $U_P=U_D=25\%$、$U_K=100\%$。此时应先改善链路，而不是增加 P 或 D 实例。

以上利用率在 JSON 中用 0–1 的小数，CLI 按 P/D/KV 顺序显示百分比。它们表示给定负载下、按系统可达吞吐推算的服务能力使用比例，**不是 GPU 算力利用率、HBM 利用率或实际到达流量的监控值**。未用容量比例为 $1-U$。

## 5. 算例：8 张 H200 如何分配？

复现 [示例配置](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml) 中的 Qwen2.5-7B 模拟结果：

```bash
.venv/bin/llmsim search -c examples/search.yaml --mode disaggregated -o out/pd-ratio
```

查看生成的 `search.json` 中 `recommendations.disaggregated.max_tps`。此例输入 4096 token、输出 256 token，目标为 TTFT ≤ 800 ms、TPOT ≤ 20 ms，候选范围 1–8 卡。

| 指标 | Prefill | Decode |
|---|---:|---:|
| 实例数 | 3 | 1 |
| 每实例并行配置 | TP2、PP1 | TP2、PP1 |
| 全局并发 | 8 | 48 |
| 最忙实例 Batch | 3 | 48 |
| 配比公式的有效 Batch | 8/3 | 48 |
| 单实例服务时间 | TTFT = 164.0916 ms | TPOT = 3.59455 ms |
| 每实例请求吞吐 | 16.251 请求/s | 52.162 请求/s |

代入公式：

$$
\frac{N_P}{N_D}\approx
\frac{48\times164.0916}{(8/3)\times256\times3.59455}
=3.2098
$$

**该候选的连续目标为 3.21:1；枚举后的最高输出 TPS 方案为 3:1。** P 使用 6 卡，D 使用 2 卡。二者实例比与卡数比相同，仅因为每个实例都是 2 卡。

用搜索结果复核供需比：$\beta=3/3.2098\approx0.9346$。在当前配置下，P 能供给 D 处理能力的 93.46%，D 约有 6.54% 的容量未使用。

| 环节 | 计算 | 处理能力 | 服务能力利用率 |
|---|---|---:|---:|
| P 池 | $3\times16.251$ | 48.753 请求/s | 100.00% |
| D 池 | $1\times52.162$ | 52.162 请求/s | 93.46% |
| 共享 KV 链路 | $1000/4.70762$ | 212.422 请求/s | 22.95% |

P 池是瓶颈，端到端输出吞吐约为 $48.7533\times256=12{,}480.84$ token/s。分离部署的保守交接延迟为 $164.0916+8\times4.70762=201.753$ ms，满足约束。**201.753 ms 用于验收延迟，164.0916 ms 才用于计算 P 实例服务能力。**

## 6. 从连续目标到可部署的整数方案

设每个实例分别占 $g_P,g_D$ 张卡，预算为 $G$ 张。以连续目标 $r=\mu_D/\mu_P$ 为起点，可以用下式估计满预算时的实例数：

$$
N_D^* = \frac{G}{r g_P+g_D},\qquad N_P^*=rN_D^*
$$

实际方案要满足 $N_P,N_D\ge1$ 且为整数，$N_Pg_P+N_Dg_D\le G$。若 P 为 TP4、D 为 TP2，实例比 3:1 对应 **12:2 即 6:1 的卡数比**，而不是 3:1。

每次改变实例数或拓扑，都需要重新计算 Batch、TTFT 和 TPOT。当前[搜索实现](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/deploy/search)枚举候选整数对，而不是将连续目标直接四舍五入：

1. 先检查并行合法性、显存、最大上下文、总卡数和 Decode 并发容量。
2. 共享链路按每请求 $t_{KV}$ 毫秒建模。池级请求吞吐和系统输出吞吐为：

   $$
   R=\min\left(N_P\mu_P,\ N_D\mu_D,\ \frac{1000}{t_{KV}}\right),\qquad
   \mathrm{TPS}_{\mathrm{system}}=R\times\mathrm{OSL}
   $$

3. 搜索按 $W_P\times\mathrm{TTFT}_P+C_P\times t_{KV}$ 保守估算最后一批的交接时间，$W_P$ 为 Prefill 波数。过滤 TTFT、TPOT 和最低输出 TPS 不达标的方案。
4. 在可行集合内分别比较最少卡数、最低 TTFT、最低 TPOT、最高输出 TPS 和最高每卡 TPS。`pd_ratio` 是所选方案的整数实例比，`target_p_per_d` 是该负载点的连续目标。**不同目标可能对应不同配比。**

## 7. 何时不能直接套用？

- **首 token 在 P 侧生成**：若 OSL 包含首 token，且 D 只生成剩余 token，则容量公式中 D 的工作量改为 $(\mathrm{OSL}-1)\times\mathrm{TPOT}_D$。OSL=1 且无需 D 工作时，应单独处理。项目当前搜索为便于比较，统一按 OSL 步计；复核项目结果时不要混用两种口径。
- **多个完整批次也能跨 PP stage 重叠**：单批 TTFT 不一定等于稳态出批间隔。实测稳态容量应使用相邻完成批次的平均间隔，或直接使用单实例完成请求数/秒。项目当前使用同一首批内各 chunk 重叠后的完整时间。
- **长短请求混合、连续批处理或投机解码**：以同一统计窗口的实际完成请求数和有效输出 token 为准。不要使用 `max_num_seqs` 代替有效 Batch，也不要把分别测得的 P99 TTFT、P99 TPOT 当成平均服务时间。
- **链路已饱和**：若 $1000/t_{KV}$ 小于两池能力，继续增加 P 或 D 实例无法提高端到端吞吐。优先检查 KV 传输和带宽预算。

本例为离线估算，不是生产环境的 P99 保证。相关文档：[并行配置](README.md) · [自动部署搜索](../search/README.md) · [部署搜索复现基线](../../maintenance/claude-project-handoff.md#reproduce)。
