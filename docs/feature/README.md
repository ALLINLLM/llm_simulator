# llmsim 功能与使用指南

[返回项目首页](https://github.com/ALLINLLM/llm_simulator/blob/master/README.md) · [培训与实操](../training/README.md) · [示例配置](https://github.com/ALLINLLM/llm_simulator/tree/master/examples) · [项目理解与优化记录](../maintenance/claude-project-handoff.md)

下列命令都从仓库根目录执行，默认已按首页说明安装依赖并激活 `.venv`。**不必切到文档目录**。Python 片段可在同一环境运行，命令后的结果读取片段依赖前一步生成的文件。

## 按任务查找

| 想做什么 | 阅读顺序 | 建议先用的配置或输出 |
|---|---|---|
| 第一次估算部署可行性 | [配置与校准](config/README.md) → [显存与量化](model/memory-quantization.md) | [search.yaml](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml) → `report.json` |
| 确认模型结构、支持新架构 | [模型](model/README.md) → [Layer](layer/README.md) → [算子](operator/README.md) | [Qwen](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_qwen.yaml) → `model.json`、`graph.json` |
| 解释 MoE 小批量 Decode 的权重流量 | [MoE 建模与手算](model/moe.md) → [共享专家池](parallel/README.md#dp-与-ep-共享专家池) | [共享池示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_shared_ep.yaml) → `profile.xlsx` |
| 定位形状或精度问题 | [图导出与排错](layer/graph.md) → [算子](operator/README.md) → [Profile](profile/README.md) | [混合精度](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_mixed_dtype.yaml) → `profile.xlsx` |
| 判断加卡能否降低延迟 | [并行](parallel/README.md) → [Profile](profile/README.md) | [SP](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_parallel.yaml)、[CP](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_cp.yaml) |
| 在 SLA 内找最少卡或最高吞吐 | [部署搜索](search/README.md) → [PD 配比与供需比](parallel/pd-instance-ratio-zh.md) → [命令生成](search/deploy.md) | [搜索示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml) → `search.json` |
| 更换加速卡、录入新规格 | [后端目录](backend/README.md) → [NVIDIA GPU](backend/nvidia.md) / [AMD GPU](backend/amd.md) / [Ascend NPU](backend/ascend.md) | `llmsim list-backends` |

## 建议的第一次实验

固定模型和负载，不要同时更换后端、量化方式和并行方案。以下四步都使用同一份本地配置：

```bash
llmsim infershape -c examples/search.yaml -o out/guide/shape
llmsim analyze -c examples/search.yaml -o out/guide/base
llmsim profile -c examples/search.yaml -o out/guide/cost
llmsim search -c examples/search.yaml -o out/guide/plans
```

1. `shape/graph.json`：检查 `issues`、权重分片和输入输出维度。没有报错只说明模板形状自洽。
2. `base/report.json`：先看 `warnings` 和 `memory.fits_single`，再看 `compute.ttft_s`、`tpot_ms`、`throughput_tps`。注意秒与毫秒的区别。
3. `cost/profile.xlsx`：比较两个阶段的第一大热点。PP 有重叠时，热点的去重工作量与表尾的关键路径耗时不同。
4. `plans/search.json`：先确认 `status`、`limits` 和 `search_space`，再读 `recommendations`。搜索候选与前面三步的基线不必相同。

## 常见术语

| 名称 | 在本项目中的含义 |
|---|---|
| ArchProfile / Profile | 前者指从模型配置选择的架构实现；后者指 `llmsim profile` 的算子成本与 Excel 报表。 |
| Layer / Operator / Tensor | 层负责组装权重和计算过程；算子描述一次操作；张量承载形状、类型、生产者和消费者。 |
| Prefill / Decode | 处理输入前缀 / 逐步推进输出。ISL、OSL 分别是输入和输出 token 数，Batch 是同批请求或序列数。 |
| TTFT / TPOT | 完成首个输出 token 的延迟估计 / 后续每个有效输出 token 的步时。不要将 TPOT 再除以 Batch。 |
| RPS / TPS | 每秒请求数 / 每秒 token 数。PD 比较服务能力时先换算成同一请求口径。 |
| rank / stage / 实例 | 此处按每个设备一个 rank；一个流水线段可含多 rank；一个独立实例包含所有段。 |
| GB / GB/s / TFLOPS | 十进制容量 / 每秒十亿字节 / 每秒万亿次浮点运算。矩阵乘加按 2 FLOPs 计。 |

## 开发与复查

从 [CLI](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/cli/main.py) 和 [SIMWorker](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/worker/worker.py) 追踪配置装配。`analyze` 与 `profile` 经过 [SIMEngine](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/engine.py)；`search` 直接调用搜索模块。图、算子工作量和并行合法性均由[模型](model/README.md)提供；排查分歧时先比较同一执行上下文的输入。专题页末尾列出对应代码和测试。

[依赖方向回归](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_architecture.py) 检查显式包内导入、独立进程中的报表隔离及已移除路径是否被重新引入。分析与搜索都使用 [Sim](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/analysis.py)；修改 [Excel 展示](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/profile/report.py) 不应改变模型统计或计时。

```bash
HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1 uv run --locked --extra dev pytest -q
```

报告是静态估算。发表对比结果时，至少保存模型配置、场景 YAML、硬件表、校准文件和原始报告。仅保存一个 TTFT 数值无法复现对比。

## Python 导入迁移表

旧路径已移除，不再转发。下表所有路径均相对于 `llmsim`。CLI 子命令不变；场景 YAML 的硬件字段须迁入 `hardware`，并行字段迁入 `framework.parallel`，详见[配置迁移](config/README.md)。

| 原入口 | 现在使用 |
|---|---|
| `comm`、`comm.quant`、`model.attributes`、`model.resolver` | `model.metadata`（`QuantSpec`、`DTYPE_BYTES`、`ModelMeta`、`resolve_model` 等） |
| `config.HardwareConfig`、`SimConfig.backend_name` / `.cpu` / `.gpu_yaml` | `backends.HardwareConfig`、`sc.hardware.backend` / `.cpu` / `.gpu_yaml` |
| `sim.load_calibration`、`worker.calib` | `config.load_calibration()`、`worker.sc.calibration`（策略）；设备参数看 `worker.sc.hardware.calibration` |
| `util.pkg_config_path`、`util.load_yaml_merge` | 包资源用 `util.load_resource_yaml(包名, 文件名)`；场景和硬件各自解析覆盖项 |
| 旧版 `compute_estimate` 的分散参数 | `sim.compute_estimate(arch, sc, gpu, phases=...)`；完整分析走 `worker.run_analysis()` |
| `config.gpu` 及其厂商模块 | `backends.gpu`、`backends.gpu.amd`、`backends.gpu.nvidia` |
| `backends.GPU_CATALOG` | `backends.get_gpu()`、`backends.list_backend_names()` 或 `backends.load_gpu_catalog()` |
| `graph.ir`、`model.ir`、`model.modelspec`、`model.parallel`、`config.ParallelConfig` | `model.structure`（`Graph`、`TensorSpec`、`ModelSpec`、`ParallelConfig`、`validate_parallel`） |
| `model.registry` | `model.structure.registry` |
| `graph.infershape`、`model.execution_context` | `model.execution`（`infer_shapes`、`run_validation`、`ExecutionContext`、`ValidationIssue`） |
| `model.stats`、从 `graph.infershape` 或 `model.execution` 取统计函数 | `model.statistics`（`WeightStats`、`operator_stats`、`compute_flops_graph` 等） |
| `model.layers.base_layer`、`model.layers.deepseek_layers` | `model.layers`、`model.layers.deepseek`；整模构造入口为 `model.models.base.create_archprofile_obj` |
| `model.layers.context`、`model.layers.pipeline`、`model.layers.sequence` | `model.layers.parallel` 下的同名模块 |
| `profile.cost` | `sim.timing` 计时、`sim.workload.schedule` 调度、`model.operators.work` 执行路径常量 |
| `util.io` | `util` 读写文件、`report` 渲染报告、`sim.analysis.AnalysisResult` 保存结果 |

图级 FLOPs 已应用真实分片，不再接收无效的 `tp`、`ep` 参数。解析模型用 `flop_components()` 读取未校准的线性与 Attention 分项，计时系数由 Sim 应用。模型参数从 `weight_stats` 读取；部署命令直接读取 `DeployPlan.command`。
