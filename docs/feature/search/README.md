# 自动部署搜索：在卡数和延迟约束内选方案

[功能索引](../README.md) · [PD 实例配比与负载平衡](../parallel/pd-instance-ratio-zh.md) · [把推荐转换为命令](deploy.md)

`llmsim search` 比较 Prefill 和 Decode 共用一组实例的 `colocated` 方案，以及独立实例池的 `disaggregated` 方案。它只选配置，不分配资源、不启动服务。**先明确目标是减少卡数、降低延迟还是提高系统吞吐。** 这三种目标通常对应不同方案。

本次搜索在同一份 `hardware` 配置上比较候选。`search.json` 的 `workload.backend` 是输入 `hardware.backend` 的设备键。跨设备比较需分别运行，保留各自的有效带宽、CPU 与校准文件，见[方案答辩示例](../../training/deployment.md)。

## 1. 运行第一次搜索

```bash
llmsim search -c examples/search.yaml -o out/search/demo
llmsim search -c examples/analyze_qwen.yaml -o out/search/custom --mode both \
  --ranks 1 8 --prompt-tokens 2048 --max-ttft-ms 1500 --max-tpot-ms 20 --min-tps 0
```

第一条使用[完整示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml)，第二条给普通分析配置补上搜索约束。搜索前仍会解析基础场景，因此初始模型路径、硬件与并行组合也必须合法。

## 2. 搜索空间与默认值

`from llmsim.deploy.search import search_deployments` 入口不变。[api.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/deploy/search/api.py) 串起以下模块：

- [constraints.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/deploy/search/constraints.py) 校验参数，调用模型的拓扑约束，按卡数、TTFT、TPOT、TPS 的顺序记录首个不满足的方案约束。
- [candidates.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/deploy/search/candidates.py) 枚举并评估实例池，检查显存及并发，产生合部署与 PD 组合。
- [plans.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/deploy/search/plans.py) 定义 `Pool`、`Plan`，估算服务能力、KV 传输瓶颈和供需比。
- [ranking.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/deploy/search/ranking.py) 对满足约束的方案逐个更新五个目标的最优值。排序键完全相同时，保留先生成的方案。

Search 负责候选枚举、预算和 SLA 排序。候选与单场景分析共用 [estimate_compute](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/analysis.py)，直接读取批量和时延，不依赖 Excel 行顺序或 Profile 报表。先用 [ParallelConfig.required_cards](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/parallel.py) 排除超预算拓扑，再通过 `ArchProfile.validate_parallel` 执行与构图、分析及 Profile 相同的模型约束。更换 TP、Attention TP 或 EP 时重建权重。共享专家池改变 DP 时也要重新评估 EP 和显存；拒绝原因按模型返回的 `LayoutError.reason` 统计。

以下是可放在场景 YAML 顶层的 `search` 片段：

```yaml
search:
  mode: both
  world_size: [1, 8]
  max_ttft_ms: 800
  max_tpot_ms: 20
  min_tps: 0
  tp_sizes: [1, 2, 4]
  pp_sizes: [1, 2, 4]
  pcp_sizes: [1]
  dcp_sizes: [1]
  kv_bandwidth_gbps: 50
  kv_latency_us: 10
```

| 参数 | 含义与取值 |
|---|---|
| `mode` | `both`（默认）、`colocated` 或 `disaggregated`。只选一种时，JSON 仍有 `overall` 分组。 |
| `world_size` | 全部物理卡数的闭区间。YAML 中整数等价于 `[1, 上限]`，默认 `[1, 8]`。命令行用 `--world-size MIN MAX` 或 `--ranks MIN MAX`。 |
| `max_ttft_ms`、`max_tpot_ms` | 两项都要求正数，单位毫秒。也接受 `max_ttft`、`max_tpot`；命令行可用 `--max-ttft`、`--max-tpot`。 |
| `prompt_tokens` | 可选，覆盖 Prefill 与缺省输入长度；显式 `infer.decode.input_tokens` 仍优先。`infer.output_tokens` 必须为正。 |
| `min_tps` | 非负，默认 0。过滤的是端到端输出 token/s，不是单独的 Decode TPS。 |
| `tp_sizes`、`pp_sizes` | 非空正整数列表。不指定时在卡数、注意力头数及层数约束内枚举，再验证切分。 |
| `pcp_sizes`、`dcp_sizes` | 默认分别沿用基础并行配置，不会自动尝试所有 CP 组合。要比较关闭和启用，列表应包含 1。 |
| `kv_bandwidth_gbps`、`kv_latency_us` | 跨池**共享有效**带宽，默认 50 GB/s；单请求启动延迟默认 10 μs。不同于 TP/PP 的卡间带宽。 |

命令行只覆盖暴露出来的字段；并行候选列表及跨池链路参数请写进 YAML。模型、设备型号、量化、分块策略、SP 和 EP 开关不随搜索改变。独立 EP 按候选单段组宽调整；若基线为[跨 DP 共享专家池](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_shared_ep.yaml)，则每个候选用 `EP = 单段组宽 × 实例数` 重建专家分片并复核显存。即使单副本无法容纳权重，也继续检查更多实例。实例数由搜索枚举，不固定为基线 DP。每池内部采用同一拓扑，P 和 D 可选择不同拓扑，但不能在一次搜索中指定两种硬件。

## 3. 读取推荐结果

```python
import json
from pathlib import Path

result = json.loads(Path('out/search/demo/search.json').read_text())
print(result['status'], result['feasible'], result['rejections'])
for name, plans in result['recommendations'].items():
    for objective in ('min_ranks', 'max_tps'):
        plan = plans.get(objective)
        if plan:
            print(name, objective, plan['ranks'], plan['mode'],
                  round(plan['tps'], 2), plan['bottleneck'], plan['pd_ratio'])
```

- `workload`、`limits`、`search_space`、`timing_model`：复核输入、延迟上限、候选范围和计时路径。`analytic` 表示没有逐算子图。
- `recommendations.overall`：所有可行方案一起比较。按模式读 `colocated` 或 `disaggregated` 可避免将两者混在一起。没有可行解的分组是空字典。
- `min_ranks`、`min_ttft`、`min_tpot`、`max_tps`、`max_tps_per_rank`：分别最少物理卡、最低两项延迟、最高系统输出吞吐和最高每卡输出吞吐。最少卡同分优先更高 TPS，性能同分优先少卡。
- `prefill` / `decode`：给出池的拓扑、`instances`、总 `ranks`、每卡显存和批量。合部署仅用 `prefill` 保存共享池，`decode` 为 `null`，不要漏看共享池中的 `decode_batch` 和 `tpot_ms`。

以示例的 `disaggregated.max_tps` 为例，3 个 TP2 的 P 实例和 1 个 TP2 的 D 实例共用 8 卡，实际 P:D 是 3:1，连续目标约 3.21:1。`pd_balance_ratio ≈ 0.9346` 表明 P 较慢；KV 未饱和时 D 的可用服务能力约有 6.54% 尚未使用。这是给定模型与校准的模拟结果，不能直接外推到其他请求长度。

## 4. 如何计算和筛选

`analyze` 看首批；搜索要覆盖指定并发的最后一批。对同一 P 池，设首批耗时为 T、需要 W 波、全局 P 并发为 C。合部署 TTFT 估计为 `W × T`，分离时再加 `C × kv_ms_per_request`。后一项按所有请求共享链路、无额外重叠估算，并非线上 P99。Decode 要能同时容纳指定并发，否则淘汰该 D 候选。

设两阶段单独的池级处理能力为 `RP` 与 `RD`，单位请求/s：

- 合部署共享资源，`R = 1 / (1/RP + 1/RD)`，不假设 P、D 能同时满速运行。
- 分离部署，`tKV = KV_bytes / (共享带宽GB/s × 10^6) + 启动μs / 1000`，单位 ms。`R = min(RP, RD, 1000/tKV)`。每请求传输全模型逻辑 KV 一次，不重复乘 TP 副本。
- `tps = R × output_tokens`。`pd_balance_ratio = RP/RD` 只比较两池；容量利用率分别是系统 RPS 除以 P、D、KV 各自能力。网络慢时两池都可能低于 100%。[配比推导与实例](../parallel/pd-instance-ratio-zh.md)说明如何处理不均匀 Batch 和不同实例卡数。

## 5. 无解时不要先放宽全部限制

`status: infeasible` 时返回码 1，仍可读 `search.json`。先检查 `rejections`：

| 计数 | 应核对 |
|---|---|
| `context_length`、`memory` | 输入加输出长度、模型位置上限、`max_model_len`、`max_num_seqs`、量化和单卡容量 |
| `tp_divisibility`、`ep_divisibility`、`parallel_constraints` | 注意力头、KV 副本、专家数和[并行规则](../parallel/README.md) |
| `topology_budget`、`rank_budget`、`no_pd_pair` | 是否能同时容纳完整 P、D 实例；两池卡数要相加 |
| `decode_capacity` | 每池并发是否超过 `instances × decode_batch`；增加副本或检查 token 预算 |
| `no_interconnect`、`ttft`、`tpot`、`tps` | 链路参数、等待波数和真正受限的阶段。先单独改一项重跑。 |

计数覆盖拓扑、池和组合三个层次，不是互斥的全局候选总数。`search` 选项错误（如未知键）会打印错误并返回 2，这与无解不同。搜索仅在所选离散空间内最优，不保证真实引擎能运行每个组合。

实现：[搜索包](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/deploy/search) · [CLI](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/cli/main.py) · [小规模穷举与边界测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_search.py)。
