# 第三讲：从搜索结果到一份可验证的部署建议

[课程首页与安装](README.md) · [上一讲：实验](labs.md) · [搜索字段速查](../feature/search/README.md)

假设你要向评审人说明为什么申请 8 张卡，而不是 2 张。只展示一个最高 TPS 不够：需要说明负载、业务目标、用卡量、候选间的取舍，以及哪些假设尚未实测。

## 1. 先定约束，再选目标

打开 [search.yaml](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml)。`world_size: [1, 8]` 是所有实例合计的物理卡数范围。`max_ttft_ms: 800`、`max_tpot_ms: 20` 是延迟上限，`min_tps: 0` 表示本次没有最低系统吞吐要求。`mode: both` 同时比较：

- **合部署（colocated）**：同一实例池轮流处理两个阶段，省去跨池交接。模型按每请求服务时间相加估计 `RPS = 1 / (1/R_P + 1/R_D)`。
- **分离部署（disaggregated）**：Prefill 池把 KV 交给 Decode 池。两侧可选不同并行拓扑，稳态 `RPS = min(R_P, R_D, R_KV)`。最慢的一环决定整条路径的能力。

`R_P`、`R_D`、`R_KV` 都用请求/秒，不能把输入 token/s 和输出 token/s 直接取最小值。固定输出长度时，系统 `TPS = RPS × OSL`。搜索比较的是给定候选集合，不保证所有硬件、框架或调度策略下的全局最优。

```bash
python - "$OUT" <<'PY'
from pathlib import Path
import json, sys
s = json.loads((Path(sys.argv[1]) / 'base/search.json').read_text())
print(s['status'], s['feasible'], s['rejections'])
for group, plans in s['recommendations'].items():
    for goal in ('min_ranks', 'min_ttft', 'min_tpot', 'max_tps', 'max_tps_per_rank'):
        plan = plans.get(goal)
        if plan:
            print(group, goal, plan['mode'], plan['ranks'], round(plan['ttft_ms'], 2),
                  round(plan['tpot_ms'], 3), round(plan['tps'], 2), plan['bottleneck'])
PY
```

输出列依次是分组、目标、模式、物理卡数、TTFT ms、TPOT ms、系统 TPS、瓶颈。基线有 23 个合部署和 141 个分离部署可行方案。`overall.min_ranks` 的两卡方案能满足当前延迟要求，但约 3476 TPS；若业务明确需要 10,000 TPS，就必须把这一条件写入搜索，而非只按最少卡推荐。

```bash
llmsim search -c examples/search.yaml --min-tps 10000 -o "$OUT/sla"
```

在当前候选集合中，增加 10,000 TPS 下限后，`sla/search.json` 的 `recommendations.overall.min_ranks.ranks` 从 2 变为 8。申请更多卡的理由是业务吞吐要求，而不是搜索上限恰好设成了 8。

若没有可行解，先看 `rejections`：并行组是否合法、显存是否超限、预算是否不足、哪项延迟或吞吐不满足。一个候选可能在第一道未通过的条件处就停止检查，不能把拒绝计数当成相互独立的故障概率。

## 2. 手算为什么推荐 3:1

读 `recommendations.disaggregated.max_tps`。此方案两侧每个实例都是 TP2，Prefill 有 3 个实例，Decode 有 1 个实例，共 `3 × 2 + 1 × 2 = 8` 张卡。实例数之比与卡数之比在本例恰好相等；如果两池每实例卡数不同，请分开读 `pd_ratio` 和 `pd_rank_ratio`。

| 服务环节 | 从搜索结果取值 | 能力估算 |
|---|---|---:|
| Prefill | 8 条请求，3 个实例，最多每实例 3 条，一轮约 164.092 ms | `8 / 0.164092 ≈ 48.75 RPS` |
| Decode | 48 条活跃序列，步时 3.59455 ms，输出 256 token | `48 / (0.00359455 × 256) ≈ 52.16 RPS` |
| KV 交接 | 共享链路每请求约 4.70762 ms | `1000 / 4.70762 ≈ 212.42 RPS` |

- 最慢的是 Prefill，系统约 `48.7533 × 256 ≈ 12,480.84 TPS`。不能把 3 个 Prefill 实例都当作满批 3 条，实际只有 8 条。
- 连续目标 `P/D = 单个 D 实例能力 / 单个 P 实例能力 ≈ 52.16 / (48.75 / 3) ≈ 3.21`。整数方案 3:1 时，D 池约有 `1 − 48.75/52.16 ≈ 6.5%` 的服务能力未用。这不是 GPU 硬件计数器的空闲率。
- 搜索 TTFT 按本轮最后一批的完成时间估算。本例一轮 Prefill，加 8 次共享链路交接：`164.092 + 8 × 4.70762 ≈ 201.75 ms`。不要用此数替换四卡基线的首批 TTFT。

换了并发或输入输出长度，要重新计算两个池的实际批量与服务时间。不要把 3:1 写成固定的采购比例。详见[完整配比推导](../feature/parallel/pd-instance-ratio-zh.md)。

## 3. 推翻一次自己的推荐：把跨池带宽降为十分之一

`hardware.interconnect_bw_gbps` 影响模型内部的多卡通信；`search.kv_bandwidth_gbps` 是两个实例池交接 KV 的**共享有效带宽**。本实验只改第二项，不改卡间链路，也不放宽延迟上限。

```bash
python - "$OUT" <<'PY'
import sys, yaml
from pathlib import Path
cfg = yaml.safe_load(Path('examples/search.yaml').read_text())
cfg['search']['kv_bandwidth_gbps'] = 5
(Path(sys.argv[1]) / 'slow.yaml').write_text(yaml.safe_dump(cfg))
PY
llmsim search -c "$OUT/slow.yaml" -o "$OUT/slow"
python - "$OUT" <<'PY'
import sys, json
from pathlib import Path
for case in ('base', 'slow'):
    s = json.loads((Path(sys.argv[1]) / case / 'search.json').read_text())['recommendations']
    pd = s['disaggregated']['max_tps']
    best = s['overall']['max_tps']
    print(case, '分离瓶颈', pd['bottleneck'], round(pd['tps'], 2),
          '总体推荐', best['mode'], round(best['tps'], 2))
PY
```

| 共享有效带宽 | 分离部署瓶颈 | 分离最高 TPS | 所有方案最高 TPS |
|---|---|---:|---:|
| 50 GB/s | Prefill | 12,480.84 | 12,480.84，分离 |
| 5 GB/s | KV 链路 | 5,448.41 | 11,072.30，合部署 |

优先验证什么？先测多实例并发下的 KV 有效交接能力，而不是先给 Decode 池加卡。即使单机卡间链路很快，跨池共享带宽也可能让部署选择反转。

## 4. 从模拟到上机

```bash
llmsim gen-deploy -c examples/search.yaml
```

这条命令只显示**输入场景**的启动模板，不会读取 `search.json` 自动改成胜出方案。要生成候选模板，先按推荐结果分别写回 TP、PP、DP 实例数等，再复跑 `analyze`。分离部署需分别准备两池配置，并额外设计路由、KV 传输和资源绑定。[命令映射与双池示例](../feature/search/deploy.md) 提供转换步骤。

本地示例只有结构配置，没有权重。不要直接执行模板。上线前至少核对以下项目：

1. **服务目标**：真实 ISL/OSL 分布、缓存命中、并发和突发到达，以及 P50/P95/P99 的验收定义。
2. **设备条件**：设备型号、可用显存、精度和内核支持、卡间与跨池链路实测。确认 GB/s 与 Gb/s、单向与双向没有混用。
3. **软件条件**：模型和 tokenizer 修订版、框架和驱动版本、命令参数、专家布局、批处理上限。另行验证量化精度和回答质量。
4. **校准和复验**：用一组实测负载校准计算、HBM、互联与 CPU，保留另一组独立负载做验证。记录 `相对误差 = (模拟值 − 实测值) / 实测值`。若误差随长度或批量系统性增大，先检查输入、模型结构与调度假设，不要只调一个全局系数。

**课堂答辩示例：**「当前延迟约束下，两卡是先测的低成本方案。若目标是 10,000 输出 token/s，八卡合部署和高速网络下的八卡分离都值得测试。分离的吞吐优势依赖跨池传输；共享带宽只有 5 GB/s 时，模拟推荐反转。因此先实测 KV 交接和并发延迟，再决定是否拆池。」

交付时附上代码版本、模型配置、场景 YAML、设备与校准文件、原始报告和未验证假设。不要把这里的数值写成实机 SLA 承诺。
