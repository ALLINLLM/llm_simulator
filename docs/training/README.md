# llmsim 实战课：用模型配置做推理部署选型

**给你 8 张卡，应该用几张？Prefill 和 Decode 要不要拆开？** 先别急着申请整机。把模型结构、单卡规格、并发和延迟目标写下来，`llmsim` 就可以在普通电脑上筛选值得实测的方案。它读取模型的 `config.json`，不加载权重，不生成文本，也不要求安装推理引擎。

本课用同一组请求贯穿容量预算、算子热点和部署搜索。完成后，你应能解释一个推荐方案为什么胜出，以及改变哪个假设会让结论反转。

## 一分钟介绍：从 8 卡预算到两份候选方案

假设要为 Qwen2.5-7B 结构的模型选型。输入 4096 token，输出 256 token，首 token 上限 800 ms，后续每 token 上限 20 ms。准备 8 条 Prefill 和 48 条 Decode 请求，允许使用 1–8 张 H200。运行仓库的 [search.yaml](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml)，得到以下**静态估算**：

| 要回答的问题 | 候选方案 | 搜索 TTFT | TPOT | 系统输出 token/s |
|---|---|---:|---:|---:|
| 满足约束最少用几张卡？ | 2 卡，单实例 TP2 合部署 | 435.86 ms | 3.59 ms | 3,475.75 |
| 8 卡内合部署最高吞吐是多少？ | 8 卡，合部署 | 122.06 ms | 1.47 ms | 11,072.30 |
| 8 卡内系统吞吐最高的是哪种？ | 8 卡，3 个 Prefill 实例、1 个 Decode 实例，每实例 TP2 | 201.75 ms | 3.59 ms | 12,480.84 |

如果目标只是满足延迟约束，先验证两卡。若更重视峰值吞吐，再比较两种八卡方案。最后一行并不是所有指标都好：与八卡合部署相比，它的两项延迟都更高，而且依赖池间 KV 传输。把共享有效带宽从 50 降到 5 GB/s，**最高吞吐的推荐会换成合部署**。这就是上机前值得查清的一条网络条件。

## 为什么用静态模拟

- **在设备到位前做容量规划。** 把常驻权重、KV 预留、激活和碎片分开看。发现问题后，能区分换更大显存、切分模型和调整服务长度三种不同决策。
- **在压测前缩小范围。** 固定负载和精度，逐一改变并行度、设备或带宽。不必为每个候选都下载权重、起服务、准备一套机器。
- **能追问数字的来源。** 对有计算图的模型，可从 Excel 热点追到算子的输入输出、数据类型、调用次数、计算量和字节数。对只有解析公式的模型，工具会明确缺少哪些明细。
- **方便跨团队复核。** 交付模型配置、场景、硬件假设与结果文件，其他人可以复跑、修改单个假设、质疑结论。无需共享提示词正文或真实业务请求。

适合部署工程师、性能分析人员、硬件与平台架构师，以及需要解释方案取舍的技术售前。若问题是「实际 P99 是多少」「FP8 对回答质量影响多大」「这个版本的框架支持哪种内核」，应使用目标环境压测、质量评估和框架兼容性检查。

## 5 分钟动手

需要 Python 3.10+ 和 [uv](https://docs.astral.sh/uv/)。从仓库根目录运行；首次安装依赖可能联网。离线授课请提前完成安装，并保留 [examples/models](https://github.com/ALLINLLM/llm_simulator/tree/master/examples/models) 下的本地配置。只安装 wheel 不包含这些课堂文件。

```bash
uv sync --locked --extra dev
source .venv/bin/activate
export HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1
llmsim --version
llmsim list-backends
OUT=$(mktemp -d)
printf '本次实验目录：%s\n' "$OUT"
llmsim analyze -c examples/search.yaml -o "$OUT/base"
llmsim profile -c examples/search.yaml -o "$OUT/base"
llmsim search -c examples/search.yaml -o "$OUT/base"
```

没有 uv 时，在已激活的独立环境用 `python -m pip install -e '.[dev]'` 代替前两条命令。后续实验都在同一终端、同一仓库根目录运行。`-o` 只决定输出位置；模型及其他 YAML 的相对路径均从**当前工作目录**解析。

打开 `$OUT/base`，按顺序读：

1. `report.txt` / `report.json`：基础方案是 TP2 × PP2 的 **4 卡**，每卡约 11.72 GB，`fits_single=true` 表示每张卡各自能容纳分片，不是单卡部署。
2. `profile.xlsx`：看「热点分析」。Prefill 第一项是 `gateup_proj`，Decode 第一项是 `attn`，前者主要受算力限制，后者受访存限制。
3. `search.json`：从 `recommendations.overall` 分别读取 `min_ranks` 和 `max_tps`。不要把基础方案的 4 卡和搜索选出的 2 卡、8 卡拼成一条结论。

## 课程路线（约 75 分钟）

| 时间 | 内容 | 现场任务 |
|---|---|---|
| 5 分钟 | 本页演示 | 在看答案前，先说清楚选型目标是少卡、低延迟还是高吞吐 |
| 20 分钟 | [第一讲：从一次推理算到一张卡](principles.md) | 手算 KV、GEMM、通信时间和物理卡数 |
| 30 分钟 | [第二讲：读报告、改变量、定位瓶颈](labs.md) | 复现流水线重叠、HBM 降速、显存超限、SP 与 MoE |
| 20 分钟 | [第三讲：部署搜索与方案答辩](deployment.md) | 计算 P:D 配比，重跑慢链路，说明如何上机验收 |

只有 15 分钟时，演示本页三条命令和第三讲的慢链路实验即可。独立自学可先读每讲的问题，做完再对照答案。本文数字来自 2026-12-28 工作树的本地示例，均为模拟结果，不是硬件测评。升级后请用当前版本重新生成报告。

[项目首页](https://github.com/ALLINLLM/llm_simulator/blob/master/README.md) · [全部专题](../feature/README.md) · [场景与校准](../feature/config/README.md) · [设备目录](../feature/backend/README.md)
