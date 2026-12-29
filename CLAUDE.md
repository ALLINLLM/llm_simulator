# llmsim 项目工作指南

交接快照：2026-12-28。**[项目理解与优化记录](https://github.com/ALLINLLM/llm_simulator/blob/master/docs/maintenance/claude-project-handoff.md)** 是维护主文档，含架构、历史修正、复现基线、已知限制和后续任务。日常使用看 [README](https://github.com/ALLINLLM/llm_simulator/blob/master/README.md) 和 [功能索引](https://github.com/ALLINLLM/llm_simulator/blob/master/docs/feature/README.md)。[需求记录](https://github.com/ALLINLLM/llm_simulator/blob/master/docs/maintenance/skill_vibe.md) 与 [历史设计](https://github.com/ALLINLLM/llm_simulator/tree/master/docs/superpowers/specs) 解释项目来源，不是当前实现的完整规格。发生冲突时核对工作树、测试、实际 CLI 输出与对应版本的框架源码。

对外演示见[培训课程](https://github.com/ALLINLLM/llm_simulator/blob/master/docs/training/README.md)。修改示例、硬件假设、输出列或指标时复跑对应实验，明确区分静态估算、超容案例与实机数据。

## 开始工作

- 从仓库根目录执行命令。先看 `git status --short`，注意暂存、未暂存及未跟踪文件可能共同构成可运行版本。保留已有改动；不要把本地输出目录当成基准数据。
- 默认用中文交流和维护使用说明。常规实现选择采用有依据的合理默认值，说明会影响结果的假设。修改模型行为时一并更新对应测试、专题文档和交接记录。
- 本项目是静态估算器，不运行模型。优先使用 [本地模型配置](https://github.com/ALLINLLM/llm_simulator/tree/master/examples/models)，不需要下载权重。不可把模拟时间、厂商理论峰值或生成的启动参数称为实机验证结果。

## 最高原则：模型是唯一语义来源

- Operator 独占算子形状、类型、路由命中、FLOPs、HBM、链路字节等语义；不能在报表中覆写或补算。
- Layer 独占层内和跨层拓扑、分片、布局及通信节点插入。Model 独占模型构建、阶段上下文、模型约束及统计聚合。
- Graph 仅负责图导出。Worker、Sim、Profile、Search、CLI 只消费模型结果，负责调度、硬件标定、计时、候选枚举和展示。不要在消费端判断具体架构或算子来拼图、改张量、重算工作量。新增行为先写所属层的测试，再用[分层回归](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_model_execution.py)验证消费者一致性。

## 修改前先找正确的层级

- [模型目录导航](https://github.com/ALLINLLM/llm_simulator/blob/master/docs/feature/model/README.md#模型代码目录)：元数据归 `metadata/`，模型规格、图 IR、并行约束与注册表归 `structure/`，阶段推图归 `execution/`，权重、图计次、工作量与容量归 `statistics/`。CP、PP、SP 图变换放在 `layers/parallel/`。通用层从 `model.layers` 导入，DeepSeek 专用模板在 `layers/deepseek/`。量化规格和精度表在 `model.metadata`。删除或迁移模块时同步更新所有调用和文档，不保留纯转发文件、动态模块别名或跨层重导出。正常的包级 API 和注册逻辑除外。

- 硬件配置唯一入口是 [backends](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/hardware.py)：设备表、CPU 默认值、互联和硬件标定在该包内维护，禁止反向依赖框架、模型或模拟层。[config](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/config) 持有框架、负载、场景策略，并组合 `SimConfig.hardware`。场景 YAML 的硬件设置只接受 `hardware` 子块，并行设置只接受 `framework.parallel`，旧字段不转发。校准的应用与计时归 Sim。移动资源后检查 wheel 内两包的 YAML 和独立安装结果。
- 场景和约束：[配置](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/config.py) → [Worker](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/worker/worker.py)。模型选择：[注册表入口](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/__init__.py) → [Layer](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/layers) → [算子](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/operators) → [模型执行](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/inference.py) 与 [模型统计](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/statistics)。[Graph](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/graph) 只提供导出。
- 单卡权重与 Scale 由实际计算层持有。图已切分的 TP/EP 权重不能再除一次；无图的 `BaseArchProfile` 走独立解析路径。不要复用已被切分过的可变 `WeightSpec` 构造新拓扑。
- **区分物理 TP、Attention TP、Decode HP**。切投影权重看 Attention TP，切当前查询行看 PCP，分历史 KV 看 DCP。图推导传全局序长；不要在 Profile 再缩放一遍。详见[并行规则](https://github.com/ALLINLLM/llm_simulator/blob/master/docs/feature/parallel/README.md)。
- 成本和输出：[阶段计时](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/timing.py) 和[分析](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/analysis.py)提供结果，[Profile](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/profile) 和[搜索](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/deploy/search)分别消费。Worker、Sim、Search 不得导入报表模块；用[架构测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_architecture.py)检查依赖方向和导入副作用。通信流量由通信算子定义；PP 两端各有本地时间、端到端只计一次。检查 `analyze`、`profile`、`search` 的口径差异，不能靠调校准系数掩盖形状或计次错误。

## 最小验证

已配置 uv 开发环境时：

```bash
export HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1
uv run --locked --extra dev pytest -q --tb=short
git diff --check
```

涉及 CLI、并行、性能或报表时，再按[交接记录的复现实验](https://github.com/ALLINLLM/llm_simulator/blob/master/docs/maintenance/claude-project-handoff.md#reproduce)生成新报告。检查图错误、实际张量、显存是否可容纳、Excel 与 JSON 时间，以及搜索约束。只写明实际运行过的校验。不要自动执行生成的部署脚本。
