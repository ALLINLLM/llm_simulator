# llmsim

基于 vLLM / sglang 的大模型部署建模分析工具。

## 特性

- 部署性能建模（TTFT/TPOT/吞吐/显存），支持不同并发方式与框架优化
  （连续批处理、chunked prefill、TP/PP、投机解码、前缀缓存、量化）
- MoE 稀疏架构激活参数建模（如 DeepSeek）：每 token 仅激活 top-k experts，
  计算耗时/FLOPs 按激活参数量估算，显存仍按全量权重
- FLOPs 报告值为**单卡**视角（已按 TP 归一化），显存按 TP/PP 拆分估算
- 内置 GPU 后端目录：`910b` / `h20` / `h200` / `b200`，支持自定义规格；
  可配置 CPU 调度开销
- 模型路径解析：本地目录 → HuggingFace → ModelScope 兜底
  （只下载 `config.json`，不拉全量权重）
- 计算图重建 + infershape + 单卡结构核查（JSON IR / DOT dump）
- 生成 vLLM / sglang 部署命令
- CLI：`analyze` / `infershape` / `list-backends` / `gen-deploy`

## 安装

```bash
pip install .               # 基础安装
pip install -e .            # 开发安装
pip install .[hub,modelscope]  # 联网下载支持（可选）
python -m build             # 构建 wheel (dist/llmsim-*.whl)
```

安装后即提供 `llmsim` 命令：

```bash
llmsim --version
llmsim list-backends
```

## 快速开始（离线示例）

仓库内置一个 mock 模型目录（`examples/models/qwen2.5-7b-instruct`，仅含
`config.json`），配合示例配置可直接运行，**无需联网**：

```bash
llmsim list-backends
llmsim analyze -c examples/analyze_qwen.yaml -o out/
llmsim infershape -c examples/analyze_qwen.yaml -o out/ --expand
llmsim gen-deploy -c examples/analyze_qwen.yaml --shell -o out/
```

`out/` 下 `analyze` 会生成 `report.txt` / `report.yaml` / `report.json` /
`graph.json` / `graph.dot`；`deploy.sh` 由 `gen-deploy --shell` 生成。

- `examples/analyze_qwen.yaml`：vLLM + H200 全特性示例（chunked prefill、
  前缀缓存、量化等开关）。把 `model` 换成 HuggingFace / ModelScope repo id
  （如 `"Qwen/Qwen2.5-7B-Instruct"`）即可直接分析真实模型。
- `examples/analyze_local.yaml`：sglang + 910B 双卡（tp=2）示例，
  展示 `framework.name: sglang` 与本地模型目录用法。

## 子命令

| 命令 | 说明 |
| --- | --- |
| `llmsim analyze -c CFG [-o DIR] [--expand] [--gpu-yaml F] [--cpu-yaml F]` | 完整分析：显存 / 计算 / 吞吐 + 图与 infershape，输出 report 与 graph |
| `llmsim infershape -c CFG [-o DIR] [--expand]` | 计算图重建 + 形状推断 + JSON/DOT dump |
| `llmsim list-backends [--gpu-yaml F]` | 列出已知 GPU 后端 |
| `llmsim gen-deploy -c CFG [--framework vllm\|sglang] [--shell -o DIR]` | 生成 vLLM / sglang 启动命令 |

## 需求映射

| 需求 | 实现 | 说明 |
| --- | --- | --- |
| 1. 部署性能建模 + 并发/优化开关 + 部署命令 | `sim/`（engine/compute/memory）+ `deploy/` | TTFT/TPOT/吞吐/显存；chunked prefill、TP/PP、投机解码、前缀缓存、量化；含 MoE 稀疏架构激活参数估算；`gen-deploy` 生成启动命令 |
| 2. GPU 后端预设 + CPU 调度开销 | `backends/` + `config/gpu_backends.yaml`、`config/cpu_scheduler.yaml` | 内置 910B/H20/H200/B200，支持 `--gpu-yaml` 自定义 |
| 3. model path + HF/ModelScope 只下 config.json | `model/resolver.py` | 本地目录 → HuggingFace → ModelScope 兜底，`config_only=True` |
| 4. wheel 打包 + CLI | `pyproject.toml` + `cli/main.py` | `python -m build` 产 wheel；`llmsim` console script |
| 5. 图结构 + infershape + dump + 单卡核查 | `graph/`（builder/infershape/dump/ir）| JSON IR / DOT dump；`fits_single` / `cards_needed` 单卡核查 |

## GPU 规格数值说明

预设数值为公开规格近似，可在 `src/llmsim/config/gpu_backends.yaml` 或自定义
YAML 中修改，并通过 `--gpu-yaml` 传入。910B 为昇腾，H20/H200/B200 为 NVIDIA。

## 模型下载策略

`resolve_model` 优先本地；本地未命中时依次尝试 HuggingFace、ModelScope，
仅下载 `config.json`（`config_only=True`），据此提取架构超参与参数量，
**不下载全量权重**。离线分析请使用本地模型目录（含 `config.json`）。

## 校准

`sim/memory.py` 读取 `config/calibration.yaml`（利用率/通信/碎片系数），
可用真实 benchmark 数据更新以提升准确度。

## 可选依赖说明

- 联网下载需要 `huggingface_hub`（`pip install .[hub]`）或
  `modelscope`（`pip install .[modelscope]`）；纯本地分析无需安装。
- torch 可选（`[trace]`）：`--trace` 需要 torch + 本地模型，
  未安装时相关用例会被跳过。核心功能不需要 torch。

## 测试

```bash
python -m pytest
```

联网用例标 `network`、torch trace 用例标 `trace`，默认跳过。
