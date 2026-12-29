# llmsim：基于 vLLM/sglang 的大模型部署建模分析工具 — 设计文档

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

日期：2026-11-26
状态：已由用户确认（2026-11-26）

## 1. 背景与目标

构建一个 Python 包 `llmsim`，用于：
1. 基于 vLLM / sglang 框架分析模型部署，建立模型部署的**性能建模分析**，支持不同的并发/批处理方式，以及框架优化（chunked prefill 等）。
2. 支持不同的 GPU 后端配置（不同算力与带宽），并支持配置 CPU 调度开销。
3. 支持指定 model path；本地未找到时，通过 HuggingFace / ModelScope 联网兜底下载。
4. 生成部署启动命令（vLLM / sglang）。
5. 保留模型的**计算图结构**，支持 **infershape 校验**，支持 **dump 图形结构**以核查单卡部署结构及各算子输入/输出 shape 与 dtype。

该工具面向**选型与容量规划**（性能预估：吞吐/TTFT/TPOT/显存），同时能生成**可直接执行的部署命令**。建模精度方式为**解析公式 + 实测校准**（公式骨架，calibration 文件存放可回归的系数）。

## 2. 技术选型与设计方案

- 采用**分层模块化包**（方案 A），单 wheel 交付。
- 图来源：**模板重建为主 + 通用解析广泛支持 + 可选 torch trace 交叉验证**。
- 图 dump 格式：**JSON IR + DOT**。
- 交互形态：**Python 库 + CLI**。

## 3. 项目结构与打包

代码位于仓库根 `./`，dist 包名 `llmsim`：

```
llm_simulator/
├── pyproject.toml              # 打包配置，入口点 llmsim=llmsim.cli.main:main
├── README.md
├── config/
│   ├── gpu_backends.yaml       # GPU 预设规格
│   ├── calibration.yaml        # 校准系数
│   └── cpu_scheduler.yaml      # CPU 调度开销默认值
├── src/llmsim/
│   ├── __init__.py
│   ├── backends/
│   │   ├── spec.py             # GPUSpec / CpuOverheadSpec 数据类
│   │   └── catalog.py          # 预设 + 自定义 GPU 目录加载
│   ├── model/
│   │   ├── metadata.py         # ModelMeta 超参提取
│   │   └── resolver.py         # 路径解析 + HF/MSC 下载兜底
│   ├── graph/
│   │   ├── ir.py               # Graph / Operator / TensorSpec IR
│   │   ├── builder.py          # 模板重建 + 通用解析
│   │   ├── infershape.py       # shape/dtype 推理与校验引擎
│   │   ├── trace.py            # 可选 torch 前向交叉验证
│   │   └── dump.py             # JSON + DOT dump
│   ├── sim/
│   │   ├── config.py           # SimConfig / FrameworkConfig（开关）
│   │   ├── memory.py           # 显存模型
│   │   ├── compute.py          # FLOPs / 时延 / 吞吐公式
│   │   └── engine.py           # 组合预测出口
│   ├── deploy/
│   │   └── generator.py        # vLLM / sglang 命令生成
│   ├── cli/
│   │   └── main.py             # llmsim 命令
│   └── util/
│       └── io.py               # YAML/JSON 读写、报告打印
├── examples/                   # 示例配置
└── tests/                      # pytest
```

- 打包：`pyproject.toml`（setuptools 或 hatchling），`src` 布局，wheel 交付（`python -m build` 或 `pip wheel .`）。
- 运行时依赖：`pyyaml`；网络下载（HF/MSC、`huggingface_hub` / `modelscope`）与 torch trace 为可选依赖。
- Python 版本要求：>=3.10。

## 4. 需求 2 — GPU 后端与 CPU 开销

### 4.1 GPUSpec
字段：
- `name`：后端名
- `tflops_bf16` / `tflops_fp16`：稠密算力（TFLOPS）
- `tflops_fp8_mult`、`tflops_int8_mult`（可选）：相对 bf16 的算力乘数（用于量化分析）
- `mem_bw_gbps`：显存带宽（GB/s）
- `vram_per_card_gb`：单卡显存（GB）
- 可扩展字段保留（如厂商、互连带宽用于 TP 通信）。

### 4.2 预设（数值写入 YAML，允许覆盖/新增）
- **910B**（昇腾 Ascend 910B）
- **H20**（NVIDIA H20）
- **H200**（NVIDIA H200）
- **B200**（NVIDIA B200）

数值为公开规格的合理近似，标注为可编辑默认值，用户可在 YAML 中自定义。

### 4.3 CpuOverheadSpec
- `num_sched_cores`：调度核数
- `sched_cost_us_per_step`：每次调度步开销（us）
- `us_per_token_cpu`：每 token 的 CPU 侧调度/起步开销（us）
- 建模时作为独立界限项：CPU 开销与 GPU 计算开销取上限/叠加，避免 CPU 调度成为吞吐瓶颈（vLLM/sglang scheduler 行为相关）。

## 5. 需求 3 — 模型解析与下载

### 5.1 PathResolver
输入 `model` 字段，按以下优先级解析：
1. 本地目录：包含 `config.json` 的本地路径 → 直接使用。
2. 本地未找到（或仅为模型 id）→ 尝试 **HuggingFace** 下载（`huggingface_hub`，支持 `HF_TOKEN`、镜像 env）。
3. HF 不可用/失败 → 尝试 **ModelScope** 下载（`modelscope`，支持 `MODELSCOPE_TOKEN`、镜像）。
4. 解析目标是拿到 `config.json`（可能含权重下载开关，默认只取 `config.json` 即可完成建模；实际部署命令交由用户/部署层决定）。

### 5.2 ModelMeta 提取
从 `config.json` 提取：
- `architectures`（架构类名列表，取首个）
- `model_type`
- `num_hidden_layers`（层数）
- `hidden_size`（隐层）
- `num_attention_heads`、`num_key_value_heads`（GQA）
- `intermediate_size`（FFN）
- `vocab_size`
- `max_position_embeddings`（上下文）
- MoE：`num_local_experts` / `num_experts_per_tok` / `num_experts`
- 默认计算 dtype（解析 `torch_dtype` 或量化字段：`quantization_config` → bf16/fp8/int8/int4/AWQ/GPTQ）
- 其他影响内存/FLOPs 的超参（`head_dim` 等，若缺失则按规则推导）

提取使用白名单键 + 防御式解析；缺失必选项时报明确错误。

## 6. 需求 5 — 计算图结构与 infershape

### 6.1 图 IR
- `Graph`：`tensors: dict[TensorName, TensorSpec]` + `operators: list[Operator]` + 元数据（model、构建方式、不确定度标注）。
- `Operator`：`name`、`op_type`（embed/rmsnorm/qkv_proj/rotary/attn_score/attn_out/mlp_up/mlp_gate/mlp_down/moe_router/moe_experts/lm_head/softmax/...）、`inputs`（TensorSpec 或 shape 标注）、`outputs`（TensorSpec）、`attrs`（TP 切分规则、并行度、dtype 等）。
- `TensorSpec`：`name`、`shape`（list int 或含符号维度如 B/S）、`dtype`、`elem_bytes`、`size_kb`（可计算）、来源算子。

### 6.2 图重建（GraphBuilder）
- **模板优先**：已知架构映射到子图模板。首批模板族：
  - Dense decoder-only（Llama / Qwen / Mistral / Gemma 等）
  - MoE decoder-only（DeepSeek / Mixtral）
  - ChatGLM
  - GPT 类
  模板：`Embed → (RMSNorm/LayerNorm) → [Attn块: QKV(TP列切分)→Rotary→QK^T@V→OutProj(TP行切分) → MLP: up/gate(列)/down(行)/SiLU → Norm] × L → LMHead → Softmax`。
- **通用解析降级**：对未知 `architectures`，从 config 超参启发式推断为标准 transformer 块拓扑，并在 IR 元数据中标注 `certainty`（低）与推断依据；infershape 仍可执行（shape 依据 hidden_size/头数）。
- 层展开策略：默认"单层展开 + 层循环计数"（compact），支持 `--expand` 全层展开 dump。
- 单卡结构核查：按 TP 切分规则生成"单卡视图"——列并行算子（QKV/up/gate）输出 dim = hidden/TP，行并行算子（out/down）输入 dim = hidden/TP；从而给出单卡上各算子真实的输入输出 shape/dtype。

### 6.3 infershape 引擎
- 输入：图 + 根张量 shape（如 `[B, S, hidden]`）。
- 逐算子前向：每个 op 提供 `infer_shapes(inputs) → outputs`（shape 变换）与 `dtype 传播` 规则；支持符号维度（B/S/chunk）。
- **校验**：每个算子检查输入数量、各维度兼容性（如 attn 需要 `num_q_heads × head_dim = hidden` 等），输出校验报告（通过项/警告/不匹配项）。
- 可选 **torch 交叉验证**（`--trace`，要求本地有该模型且已装 torch）：用随机输入前向，抓取中间张量 shape/dtype 与 infershape 结果比对，报告差异。

### 6.4 dump
- `graph.json`：结构化 IR（tensors + operators + inference 结果 + 校验报告 + certainty），供程序核查。
- `graph.dot`：算子/张量节点与依赖边，可 `dot -Tpng` 可视化。

## 7. 需求 1+2 — 性能建模

### 7.1 FrameworkConfig（优化开关）
- **连续批处理**：`max_num_seqs`、`max_num_batched_tokens`、调度策略（FCFS/SPT，模型化简化为参数）、并发生请求数 `num_requests`。
- **chunked prefill**：`chunked_prefill / chunk_size_tokens`（影响峰值激活与交织）。
- **TP**：`tp_size`；**PP**：`pp_size`（流水内存切分与阶段间通信）。
- **投机解码**：`spec_decode`、`num_spec_tokens`、`draft_hit_rate`（加速比建模）。
- **前缀缓存**：`prefix_caching`、`prefix_hit_ratio`（缩减 prefill 量）。
- **量化**：`quant`（bf16/fp8/int8/int4/AWQ/GPTQ）。
- **框架**：`framework`（vllm | sglang），框架特定校准系数字典。

### 7.2 显存模型（memory.py）
- `weights` = 参数个数 × bytes/dtype ÷ TP（+量化系数）。
- `kv_cache` = 2 × layers × (num_kv_heads/TP) × head_dim × (总缓存 token 数：max_ctx × num_seqs 或配置值) × bytes/dtype。
- `activation/计算缓冲` = 峰值激活（受 chunk size 影响，chunked prefill 显著降低）。
- `fragmentation/overhead` 系数（可校准）。
- 结论：单卡是否 fit（`weights+kv+activation ≤ vram`），或所需最小卡数。

### 7.3 计算模型（compute.py）
- `prefill FLOPs ≈ 6 × N_prefill_tokens × params(+注意力项)`，`decode FLOPs ≈ 2 × N_tokens × params`每 token（+注意力项）。
- 时延 = FLOPs ÷ (TFLOPS × `utilization`（校准系数，按框架/后端）)；带宽界限 = 数据量 ÷ 带宽；取两者上限再叠加 CPU 调度开销。
- 指标输出：**TTFT**（首 chunk 完成 + 排队）、**TPOT**、**总吞吐 TPS**、**端到端时延**。
- 批处理/交织：连续批处理下 申请数量 → 有效 batch → 吞吐；sglang/vLLM 批处理差异用框架区分系数体现。

### 7.4 校准
- `config/calibration.yaml`：默认 `utilization`、注意力项系数、TP 通信系数、碎片系数、投机/前缀命中默认等。
- 后续可用真实 benchmark 结果回归更新（提供 `llmsim calibrate` 简易入口或仅文档说明；首版提供读取机制 + `calibrate` 占位）。

## 8. 需求 4 部署侧 — 命令生成（deploy/generator.py）

由 `ModelMeta + FrameworkConfig + backend` 生成可执行启动命令与参数建议：
- **vLLM**：`vllm serve <model> --tensor-parallel-size N --max-num-seqs ... --max-num-batched-tokens ... --enable-chunked-prefill --quantization ...`等。
- **sglang**：`python -m sglang.launch_server --model-path ... --tp ... --chunked-prefill-size ...`等。
- 输出：命令文本 + 参数说明；可 `--shell` 导出启动脚本。
- 当构建时未下载完整权重（只有 config.json），输出注明需先完成权重下载。

## 9. CLI 与报告

命令：
- `llmsim analyze -c cfg.yaml [-o outdir] [--trace] [--expand]`：主命令，输出报告 + `graph.json` + `graph.dot`。
- `llmsim list-backends`：列出预设/自定义后端。
- `llmsim gen-deploy -c cfg.yaml [--shell]`：生成部署命令。
- `llmsim infershape -c cfg.yaml [--trace] [--expand]`：仅图重建+infershape+dump。

配置入口 `cfg.yaml` 示例（examples/）：
```yaml
model: "Qwen/Qwen2.5-7B-Instruct"   # 本地路径或 HF/MSC id
backend: h200
cpu: {num_sched_cores: 8, sched_cost_us_per_step: 50, us_per_token_cpu: 1.0}
framework:
  name: vllm
  batch: {max_num_seqs: 64, max_num_batched_tokens: 8192, num_requests: 100}
  chunked_prefill: {enabled: true, chunk_size_tokens: 2048}
  tp: 1
  pp: 1
  spec_decode: {enabled: false, num_spec_tokens: 3, draft_hit_rate: 0.8}
  prefix_caching: {enabled: true, prefix_hit_ratio: 0.0}
  quant: bf16
infer:
  input_tokens: 512
  output_tokens: 256
```

报告：人类可读 txt + 结构化 yaml/json（含显存分解、TTFT/TPOT/TPS、fit 结论、单卡算子核查摘要）。

## 10. 测试

- `test_backends.py`：预设加载、自定义覆盖、CPU 开销。
- `test_model.py`：config 解析（dense/MoE/缺失字段容错）。
- `test_graph.py`：模板重建、通用解析降级、compact/expand。
- `test_infershape.py`：各核心算子 shape/dtype 规则、主干图推理、校验报告、TP 单卡视图切分。
- `test_sim.py`：显存公式、FLOPs/时延、chunked prefill 效果（激活下降）、TP/PP 影响、量化。
- `test_deploy.py`：vLLM/sglang 命令生成参数正确性。
- `test_cli.py`：CLI 冒烟（analyze/gen-deploy/list-backends/infershape）。
- 联网用例标记 `@pytest.mark.network`，默认跳过（CI 不联网）。
- torch trace 用例标记 `@pytest.mark.trace`，默认跳过（需 torch+模型）。

## 11. 交付物

- 完整代码、测试、示例配置、README（安装/使用/GPU 规格数值来源说明）。
- 打包为 wheel：`python -m build` / `pip wheel .` 产出 `llmsim-*.whl`（构建说明写入 README）。

## 12. 范围外 / 后续

- 真实分布式 trace（PP 物理分配细节）不做，TP/PP 采用近似建模。
- `calibrate` 命令首版为占位/机制，系数回归流程写文档。
- 不做在线负载仿真（排队细节用解析近似）。
