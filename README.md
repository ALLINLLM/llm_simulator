# llmsim：大模型推理与部署模拟器

`llmsim` 读取模型 `config.json` 和部署 YAML，估算 vLLM / SGLang 场景的单卡显存、首 token 延迟（TTFT）、后续每 token 延迟（TPOT）和吞吐。可以从一条算子的张量形状追到整批请求的关键路径，也可以在给定卡数和延迟约束下比较部署与 Prefill/Decode（PD）分离。

**这是静态模拟工具，不是推理引擎或硬件采样器。** 离线示例不需要 GPU/NPU、模型权重、vLLM 或 SGLang。估算结果用于比较方案，不代表实机性能、P99 保证或框架兼容性认证。

**[对外培训与实操课](docs/training/README.md)**：用同一组请求比较两卡与八卡，手算 KV 容量，复核 Excel 热点，并通过降低跨池带宽观察部署推荐为何改变。附[可运行的自定义设备场景](docs/training/lab/scene.yaml)。

## 快速开始

在仓库根目录执行。项目要求 Python ≥ 3.10，仓库的 `.python-version` 选择 Python 3.12。推荐使用 [uv](https://docs.astral.sh/uv/) 和 [uv.lock](https://github.com/ALLINLLM/llm_simulator/blob/master/uv.lock) 创建 `.venv`：

```bash
uv sync --locked --extra dev
source .venv/bin/activate
llmsim --version
llmsim list-backends
```

也可用 `python -m pip install .`，开发环境用 `python -m pip install -e '.[dev]'`。首次安装依赖可能需要联网。以下命令使用[本地模型配置](https://github.com/ALLINLLM/llm_simulator/tree/master/examples/models)，安装后可离线运行：

```bash
llmsim analyze -c examples/search.yaml -o out/quick/analysis
llmsim profile -c examples/search.yaml -o out/quick/profile
llmsim search -c examples/search.yaml -o out/quick/search
```

用同一份 [search.yaml](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml) 回答三个问题：

1. **当前配置能放下吗？** 查看 `analyze` 终端输出中的 `fits single card`、容量和告警；`analyze` 超容时可带警告继续输出，不等于可部署。需要结构化 JSON 或 Excel 明细时使用 `profile`。
2. **时间花在哪里？** 打开 `profile/profile.xlsx`，从「热点分析」的 `明细行号` 回查「算子明细」，在表尾查看 TTFT/TPOT 拆分和 PP 重叠节省时间。
3. **给定约束应该用多少张卡？** 看 `search/search.json` 的 `recommendations.overall.min_ranks` 和 `max_tps`，再比较 `colocated` 与 `disaggregated`。搜索不会执行部署。

这份示例的分析基线是 H200、TP2、PP2，搜索范围则是 **1–8 张物理卡**。基线指标和搜索胜出方案可能来自不同拓扑。

## 功能文档

[按任务浏览全部文档](docs/feature/README.md) · [项目理解与优化记录](docs/maintenance/claude-project-handoff.md) · [Claude 工作指南](https://github.com/ALLINLLM/llm_simulator/blob/master/CLAUDE.md) · [AMD / NVIDIA 架构与峰值推导（HTML）](docs/devices/amd-nvidia-gpu-architecture-zh.html)

| 专题 | 解决的问题 |
|---|---|
| [场景配置与校准](docs/feature/config/README.md) | 负载、分块、前缀缓存、投机解码、CPU 调度与校准参数 |
| [模型](docs/feature/model/README.md) · [显存与量化](docs/feature/model/memory-quantization.md) | 模型解析、架构路由、图模型和解析模型、权重与 KV 估算、混合精度 |
| [Layer](docs/feature/layer/README.md) · [图导出与排错](docs/feature/layer/graph.md) | 模型如何分层，线性层怎样切权重、插入通信，如何检查 `model.json` |
| [算子](docs/feature/operator/README.md) | Shape、FLOPs、HBM 和链路流量计算；怎样调用或扩展算子 |
| [并行与流水线](docs/feature/parallel/README.md) | TP、PP、DP、EP、SP、PCP、DCP 的卡数与限制，Decode 逻辑 Head 并行度（HP）及分块计时 |
| [自动部署搜索](docs/feature/search/README.md) · [命令生成](docs/feature/search/deploy.md) | 约束、候选空间、五种目标、无解排查与部署命令生成 |
| [PD 实例配比](docs/feature/parallel/pd-instance-ratio-zh.md) | 从 Batch、ISL、OSL、TTFT、TPOT 推导实例比、卡数比和供需平衡度 |
| [Profile 与热点分析](docs/feature/profile/README.md) | Excel 三张表、可聚合数据、计费精度、利用率、通信去重与校准 |
| [后端配置](docs/feature/backend/README.md) | [NVIDIA GPU](docs/feature/backend/nvidia.md) · [AMD GPU](docs/feature/backend/amd.md) · [Ascend NPU](docs/feature/backend/ascend.md)；自定义硬件与公平对比 |

## 命令与输出

| 命令 | 主要输出 | 注意事项 |
|---|---|---|
| `llmsim list-backends` | 终端规格表 | 查看可填入 `hardware.backend` 的键；`-` 表示未配置该峰值 |
| `llmsim analyze -c CFG -o DIR` | 终端汇总报告；有图时输出 `prefill/`、`decode/` 阶段目录及各自 `report.*` | 不在根目录生成 `report.*`、图或模型快照 |
| `llmsim infershape -c CFG -o DIR --expand` | `graph.json`、`graph.dot` | 只做结构检查，不写 `model.json`；无图时返回 1 |
| `llmsim profile -c CFG -o DIR` | `profile.xlsx` | 无图时仅保留分析基准和缺失说明 |
| `llmsim search -c CFG -o DIR` | `search.json` | 无可行解时仍写筛除统计并返回 1 |
| `llmsim gen-deploy -c CFG --shell -o DIR` | 终端命令及 `deploy.sh` | 不加 `--shell` 只打印；不会启动服务，也不直接读取搜索结果 |

`CFG` 是场景 YAML 路径，`DIR` 默认是当前目录。重复运行会使用相同输出文件名，建议按实验分目录。使用 `llmsim <子命令> --help` 查看完整选项。

- `--expand`：`analyze`、`infershape`、`profile`、`gen-deploy` 可按逻辑层展开；`search` 使用折叠图。
- `--gpu-yaml`：指定完整的 `backends` 设备目录，替换内置目录；`--cpu-yaml`：为读取场景的命令指定 CPU 开销。两者优先于相应场景设置。
- `--framework vllm` / `--framework sglang`：仅用于 `gen-deploy`。没有真实权重的示例只能验证命令生成，不能直接启动模型。

## 写一份自己的配置

将下面内容保存为仓库根目录的 `scenario.yaml`，运行 `llmsim analyze -c scenario.yaml -o out/scenario`。相对路径按**运行命令时的工作目录**解析，不是相对于 YAML 文件。

```yaml
model: examples/models/qwen2.5-7b-instruct
hardware: {backend: h200}
framework:
  name: vllm
  max_model_len: 8192
  parallel: {tp_size: 2, pp_size: 2, dp_size: 1}
  batch: {max_num_seqs: 64, max_num_batched_tokens: 8192}
  chunked_prefill: {enabled: true, chunk_size_tokens: 1024, pp_overlap: true}
infer:
  prefill: {num_requests: 8, input_tokens: 4096}
  decode: {num_requests: 48, input_tokens: 2048}
  output_tokens: 256
```

- **硬件字段统一放在 `hardware` 下**：`backend`、`gpu_yaml`、`cpu`、`interconnect_bw_gbps`、`topology` 和设备 `calib_yaml`。旧顶层硬件键会报错。顶层 `calib_yaml` 只调整框架和模拟策略。参见[配置迁移与覆盖规则](docs/feature/config/README.md)。
- `model` 可填本地目录、`config.json` 路径或仓库 ID。本地未命中时依次尝试 Hugging Face、ModelScope，只取配置，不拉取权重。离线时请先确认路径存在。`framework.quant` 省略时跟随 checkpoint；显式指定不会转换权重文件。
- 两阶段的 `num_requests` 和 `input_tokens` 分别回退到 `framework.batch.num_requests` 和 `infer.input_tokens`。Decode 输入是生成开始前的上下文，不是每步 Query 长度。压测可以分别设定；模拟同批请求交接时要使两侧上下文相容。
- 并行字段只写在 `framework.parallel` 下。公共字段可用 `prefill` / `decode` 子块分别覆盖两阶段的 TP、PP、DP、EP、PCP、DCP 和 SP；未覆盖字段继承公共值。`hardware.interconnect_bw_gbps` 表示卡间带宽，`search.kv_bandwidth_gbps` 表示跨池共享有效带宽，单位均为 **GB/s**。

## 比较结果前先对齐口径

| 指标 | 如何理解 |
|---|---|
| TTFT | `analyze` / `profile` 估算首批完成完整输入的时间。搜索按当前并发的最后一批估算，PD 分离另计 KV 交接。JSON 中 `compute.ttft_s` 用秒，搜索和 Excel 用毫秒。 |
| TPOT | 稳态生成一步的时间，不再除以 Batch。`compute.tpot_ms` 和搜索 `tpot_ms` 均用毫秒。 |
| TPS | `compute.throughput_tps` 是 Decode 吞吐；搜索 `tps` 是包括 Prefill、Decode 及可能的 KV 瓶颈在内的系统输出吞吐。 |
| FLOPs / 显存 | 图中 TP/EP 已按本地分片建模，不再除一次。PP 延迟要经过各段，不能简单除以 PP。[MoE](docs/feature/model/moe.md) 按全部槽位算常驻容量，按路由任务算 FLOPs，按去重命中的专家算权重读取。 |
| 卡数 | `parallel.world_size` 是单个 PP stage 的组宽，`total_cards` 是一个副本的卡数，部署还要乘 DP。`search.world_size` 则限制所有实例合计的物理卡数。 |

## 可直接修改的示例

| 需求 | 配置 |
|---|---|
| Qwen 结构和 PP 边界 | [TP4 × PP4，16 卡](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_qwen.yaml) · [TP4 × DP2 与 SP，8 卡](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_parallel.yaml) |
| DeepSeek 专家与上下文并行 | [V3 TP8 × PP4，32 卡](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v3.yaml) · [V3 TP8、EP8，8 卡](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v3_ep.yaml) · [V3.2 PCP+DCP，16 卡](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_cp.yaml) |
| 稀疏注意力与混合精度 | [V3.2](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v32.yaml) · [V4.1](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v41.yaml) · [GLM-5.2](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_glm5.yaml) · [分组件量化](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_mixed_dtype.yaml) |
| 无结构图的解析估算 | [Kimi](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_kimi.yaml) · [Qwen3.8](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_qwen3_8.yaml) · [Qwen4](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_qwen4.yaml) |
| 平台与搜索 | [SGLang + 910B 参数示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_local.yaml) · [独立阶段负载与搜索](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml) |

[DeepSeek V4 示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v4.yaml) 使用远端仓库 ID。要离线运行，请复制该 YAML，将 `model` 改为 [examples/models/deepseek-v4](https://github.com/ALLINLLM/llm_simulator/tree/master/examples/models/deepseek-v4)。

## 项目结构与开发验证

- [cli](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/cli/main.py) → [engine](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/engine.py) / [worker](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/worker/worker.py)：解析输入，装配模型和硬件，运行分析并写出报告。
- [model](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model) 是模型语义的唯一来源：[算子](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/operators) 定义形状和单次工作量，[层](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/layers) 组装拓扑、分片与通信，[模型执行](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/inference.py) 负责阶段图和调用次数，[模型统计](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/statistics) 汇总工作量和容量。
- [graph](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/graph) 只负责图导出；模型的[量化规格](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/quant.py)和[精度规则](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/dtypes.py)由 `model.metadata` 管理。旧的 Python 转发入口已移除，见[导入迁移表](docs/feature/README.md#python-导入迁移表)。
- [backends](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/backends) 定义硬件参数，装载[设备表](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu_backends.yaml)、[CPU 开销](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/cpu_scheduler.yaml)和[硬件标定](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/calibration.yaml)。[config](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/config) 组合场景，管理框架、负载与[策略校准](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/calibration.yaml)。
- [sim](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/sim) 负责设备容量判定、调度、[阶段计时](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/timing.py)与[分析编排](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/analysis.py)。分析和[部署搜索](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/deploy/search)共用同一估算入口，不依赖报表。
- [report.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/report.py) 渲染分析报告，[profile](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/profile) 输出热点和 Excel，[util](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/util) 处理通用文件读写。修改导入方向后运行[架构测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_architecture.py)。
- [测试](https://github.com/ALLINLLM/llm_simulator/tree/master/tests) · [构建配置](https://github.com/ALLINLLM/llm_simulator/blob/master/pyproject.toml) · [外部项目结构视图](https://gitdiagram.com/allinllm/llm_simulator)。源码与本地 CLI 输出优先于外部视图。

```bash
HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1 uv run --locked --extra dev pytest -q
python -m build
```

构建需要开发依赖，产物位于 `dist/`。`openpyxl` 用于回读测试，不是导出 Excel 的运行时依赖。`huggingface_hub`、`modelscope` 已在主依赖中，`hub` / `modelscope` extras 仅追加版本下限。
