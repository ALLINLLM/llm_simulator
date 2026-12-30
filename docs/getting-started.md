# 快速开始

## 1. 安装

项目要求 Python 3.10 及以上，推荐使用 Python 3.12 和 uv。

```bash
uv sync --locked --extra dev
source .venv/bin/activate
```

如果没有 uv，也可以使用 pip：

```bash
python -m pip install -e '.[dev]'
```

## 2. 开启离线模式

仓库内的示例使用本地模型配置，不需要下载权重。建议在离线环境中设置：

```bash
export HF_HUB_OFFLINE=1
export MODELSCOPE_OFFLINE=1
```

## 3. 查看设备后端

```bash
llmsim list-backends
```

设备规格、CPU 调度参数和硬件校准由 [backends](feature/backend/README.md) 管理。

## 4. 运行分析

```bash
llmsim analyze \
  -c examples/search.yaml \
  -o out/analyze
```

主要结果：

| 文件 | 说明 |
| --- | --- |
| `prefill/`、`decode/` | 两个阶段的图、DOT、模型快照和 report 文件 |
| 终端输出 | 两阶段汇总的人类可读分析报告 |

`analyze` 按阶段输出结构图、模型快照和各自的 report 文件，不在根目录重复生成：

```text
out/analyze/prefill/{graph.json, graph.dot, model.json, report.json, report.yaml, report.txt}
out/analyze/decode/{graph.json, graph.dot, model.json, report.json, report.yaml, report.txt}
```

根目录不生成 `report.*`、`graph.*` 或 `model.json`；完整汇总报告仍会打印到终端。

## 5. 生成 Profile

```bash
llmsim profile \
  -c examples/search.yaml \
  -o out/profile
```

`profile.xlsx` 包含「算子明细」「热点分析」和「统计汇总」三张表。前两张是正式 Excel Table，可直接筛选、聚合和使用结构化引用；「统计汇总」保存 E2E、校准参数和统计口径。它是静态分析结果，不会启动推理服务或采集硬件计数器。

## 6. 搜索部署方案

```bash
llmsim search \
  -c examples/search.yaml \
  -o out/search
```

从 `search.json` 读取：

- `recommendations.overall.min_ranks`：满足约束的最少卡数；
- `recommendations.overall.max_tps`：系统吞吐最高的方案；
- `rejections`：候选被筛除的原因；
- `colocated`：Prefill 和 Decode 部署；
- `disaggregated`：Prefill/Decode 分离部署。

## 7. 展开计算图

```bash
llmsim infershape \
  -c examples/analyze_parallel.yaml \
  --expand \
  -o out/expanded
```

`--expand` 便于逐层查看形状和通信边界，不是性能优化开关。

## 8. 最小场景配置

硬件设置统一放在 `hardware` 块，并行设置统一放在 `framework.parallel`：

```yaml
model: examples/models/qwen2.5-7b-instruct

hardware:
  backend: h200
  topology: nvlink
  interconnect_bw_gbps: 900
  cpu:
    num_sched_cores: 8
    sched_cost_us_per_step: 50
    us_per_token_cpu: 1

framework:
  name: vllm
  quant: bf16
  max_model_len: 8192
  parallel:
    tp_size: 2
    pp_size: 2
    dp_size: 1
    # 可选：阶段块覆盖公共字段，未覆盖字段继续继承
    prefill:
      tp_size: 4
    decode:
      tp_size: 2
      dp_size: 2
  batch:
    max_num_seqs: 64
    max_num_batched_tokens: 8192

infer:
  input_tokens: 4096
  output_tokens: 256
```

旧的顶层 `backend`、`cpu`、`gpu_yaml` 以及 `framework.tp_size` 等字段不再兼容，会直接报错。完整配置说明见[场景配置与校准](feature/config/README.md)。

## 9. 下一步

- [CLI 命令参考](cli.md)
- [模型、量化与显存](feature/model/README.md)
- [并行配置](feature/parallel/README.md)
- [部署搜索](feature/search/README.md)
- [对外培训课程](training/README.md)
