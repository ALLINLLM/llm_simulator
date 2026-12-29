# 从搜索结果到部署命令

[功能索引](../README.md) · [搜索参数与结果](README.md) · [并行规则](../parallel/README.md)

`search` 负责找方案；`gen-deploy` 读取一份场景 YAML，生成一个框架的命令模板。**两者没有自动串联**。`gen-deploy` 既不会读取 `search.json`，也不会创建 PD 路由器、KV 连接器或部署集群。

复制候选场景时保留整个 `hardware` 块，包括 `backend`、设备目录和标定文件。`--gpu-yaml`、`--cpu-yaml` 是本次命令的覆盖项，不会回写场景。部署前重查实际设备与框架，不要把仿真利用率当作启动参数。

## 1. 生成并检查模板

```bash
llmsim gen-deploy -c examples/analyze_parallel.yaml
llmsim gen-deploy -c examples/analyze_qwen.yaml --framework sglang
llmsim gen-deploy -c examples/analyze_cp.yaml --shell -o out/deploy/template
```

不加 `--shell` 只打印，加上后写入 `out/deploy/template/deploy.sh`。`--framework` 可覆盖命令生成目标；若模型使用 CP 等框架相关配置，建议直接在 YAML 改 `framework.name`，按目标框架重新校验和分析。

**不要直接运行示例脚本。** 本地样例只有配置，没有真实权重。生成器会拼接模型路径，使用可信的路径或模型 ID，并检查空格、引号、环境变量和 shell 特殊字符。上线前还需核对引擎版本、设备映射和硬件支持。

## 2. 复用搜索推荐

先运行[搜索示例](README.md)的第一条命令。以下 Python 将 `disaggregated.max_tps` 转成两个模拟场景，保留原 YAML 的量化、分块及 CPU 配置。适用于**没有额外命令行负载覆盖**的 `examples/search.yaml`。它不会执行生成的命令。

```python
from copy import deepcopy
import json
from pathlib import Path
import yaml

base = yaml.safe_load(Path('examples/search.yaml').read_text())
result = json.loads(Path('out/search/demo/search.json').read_text())
plan = result['recommendations']['disaggregated'].get('max_tps')
if not plan:
    raise SystemExit('没有符合约束的分离部署方案，请检查 rejections')
folder = Path('out/deploy')
folder.mkdir(parents=True, exist_ok=True)
for role in ('prefill', 'decode'):
    pool = plan[role]
    cfg = deepcopy(base)
    cfg.pop('search', None)
    fw = cfg['framework']
    fw['parallel'] = {k + '_size': pool[k] for k in ('tp', 'pp', 'pcp', 'dcp', 'ep')}
    fw['parallel'].update(dp_size=pool['instances'], enable_sp=pool['sp'] > 1)
    fw['max_model_len'] = pool['max_model_len']
    (folder / f'{role}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
```

```bash
llmsim analyze -c out/deploy/prefill.yaml -o out/deploy/check-p
llmsim analyze -c out/deploy/decode.yaml -o out/deploy/check-d
llmsim gen-deploy -c out/deploy/prefill.yaml --shell -o out/deploy/p
llmsim gen-deploy -c out/deploy/decode.yaml --shell -o out/deploy/d
```

- `analyze` 仍会估算两阶段。对 P 场景检查首批 `prefill_ms` 对应的 `compute.ttft_s × 1000`；对 D 场景检查 `compute.tpot_ms`。两份 `analyze` 都不含搜索中额外的跨池传输预算。
- `dp_size=instances` 在这里表达同构副本的模拟数量。如果部署系统按实例独立启动，应改为每实例 DP=1，再由编排系统启动指定数量，**不要同时乘两次**。需手工实现 P/D 角色、请求分发和 KV 交换。
- 合部署只有一个共享池，用 `plan['prefill']` 即可。迁移其他 YAML 时在 `framework.parallel` 中保留实际 `sp_min_tokens`，不要在外层重复写并行字段。命令行覆盖过输入时以结果 `workload` 为准。

## 3. 关键参数的实际映射

| 场景字段 | vLLM | SGLang |
|---|---|---|
| TP / PP / DP | `--tensor-parallel-size`、`--pipeline-parallel-size`、`--data-parallel-size` | `--tp`、`--pp-size`、`--dp` |
| EP | `--enable-expert-parallel` | `--ep` |
| PCP / DCP | `--prefill-context-parallel-size`、`--decode-context-parallel-size` | `--enable-prefill-cp` 与 `--attn-cp-size`、`--dcp-size` |
| SP | `--compilation-config` 中的 pass 配置 | `--enable-layernorm-sp`、`--layernorm-sp-min-tokens` |
| 分块 | `--enable-chunked-prefill`；开启时当前生成器用 `chunk_size_tokens` 设置 `--max-num-batched-tokens` | `--chunked-prefill-size` |
| 缓存 / 投机 | `--enable-prefix-caching`、`--speculative-config` | 关闭前缀缓存时 `--disable-radix-cache`；投机启用时生成 EAGLE 参数 |

`fp8`、`int8`、`int4` 分别映射到 `fp8`、`bitsandbytes`、`awq`；BF16 / FP16 不额外指定量化参数，通用 FP4 配置拒绝生成命令。命令映射不是量化转换。检查真实 checkpoint 的量化方式、最大上下文、全批 token 预算、显存余量及草稿模型，不能认为模拟字段均已被原样传递。`pp_overlap`、利用率及搜索 SLA 都是仿真输入。

源码：[generator.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/deploy/generator.py) · [命令行](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/cli/main.py)。回归：`pytest -q tests/test_deploy.py tests/test_search.py`。
