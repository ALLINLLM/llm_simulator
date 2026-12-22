# llmsim

基于 vLLM / sglang 的大模型部署建模分析工具。

## 特性

- 部署性能建模（TTFT/TPOT/吞吐/显存），支持不同并发方式与框架优化
  （连续批处理、chunked prefill、TP/PP、投机解码、前缀缓存、量化）
- MoE 稀疏架构激活参数建模（如 DeepSeek）：每 token 仅激活 top-k experts，
  计算耗时/FLOPs 按激活参数量估算，显存仍按全量权重
- FP8 混合精度权重统计、DeepSeek V3/R1/V3.2/V4/V4.1 与 GLM-5.2 非标准架构建模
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
pip install .[hub,modelscope]  # 联网下载支持（版本下限）；huggingface_hub/modelscope 已随主依赖安装
python -m build             # 构建 wheel (dist/llmsim-*.whl)
```

安装后即提供 `llmsim` 命令：

```bash
llmsim --version
llmsim list-backends
```

## 快速开始（离线示例）

仓库内置 mock 模型目录（`examples/models/`，仅含 `config.json`），配合示例
配置可直接运行，**无需联网**：

```bash
llmsim list-backends
llmsim analyze -c examples/analyze_qwen.yaml -o out/
llmsim infershape -c examples/analyze_qwen.yaml -o out/ --expand
llmsim gen-deploy -c examples/analyze_qwen.yaml --shell -o out/
```

`out/` 下 `analyze` 会生成 `report.txt` / `report.yaml` / `report.json`；
`graph.json` / `graph.dot` 仅在 profile 产出结构图时生成（解析型 profile 如
base/generic 无结构图时只有 report 三件套）；`deploy.sh` 由 `gen-deploy --shell` 生成。

注意：示例 yaml 中 `model` 为仓库相对路径，需在仓库根目录执行，
否则相对路径会被当作 HuggingFace repo id 解析而报错。

- `examples/analyze_qwen.yaml`：vLLM + H200 全特性示例（chunked prefill、
  前缀缓存、量化等开关）。把 `model` 换成 HuggingFace / ModelScope repo id
  （如 `"Qwen/Qwen2.5-7B-Instruct"`）即可直接分析真实模型。
- `examples/analyze_local.yaml`：sglang + 910B 双卡（tp=2）示例，
  展示 `framework.name: sglang` 与本地模型目录用法。
- `examples/analyze_deepseek_v3.yaml`：DeepSeek V3 FP8 + H200 八卡（tp=8）示例；
  配置未显式指定 `quant` 时自动采用 checkpoint 的量化方式。
- `examples/analyze_deepseek_v32.yaml`：DeepSeek V3.2 示例（TP8+EP8+PP4+fp8）。
  R1 系列无独立示例：`deepseek_r1` / `deepseek_r1_flash` 经 `model/models/__init__.py`
  正则路由到 V3 profile + reasoning 分段。
- `examples/analyze_deepseek_v4.yaml`：DeepSeek V4 示例（HF repo id
  `deepseek-ai/DeepSeek-V4-Pro`，需联网）。
- `examples/analyze_kimi.yaml` / `analyze_qwen3_8.yaml` / `analyze_qwen4.yaml`：
  Kimi / Qwen3.8 / Qwen4 通用参数化评估示例（R28 BaseArchProfile 解析式评估，
  无结构搭建、仅凭超参估算）。
- `examples/analyze_parallel.yaml`：并行配置示例（TP×DP×DCP + 采样 + 硬件互联），
  输出含 `[parallel]` 段与 `model.json`。
- `examples/analyze_deepseek_v3_ep.yaml`：DeepSeek V3 MoE 专家并行（EP==world）示例。
- `examples/analyze_mixed_dtype.yaml`：逐 weight 混合 dtype 示例
  （`quantization_config.layer_dtypes`：attention/embed/lm_head=bf16、
  experts=fp8_e4m3）。
- `examples/analyze_deepseek_v41.yaml`：DeepSeek V4.1 示例（V4 稀疏注意力体系 +
  更激进压缩默认：3 层 sliding 前缀、csa ratio 2、hca 256、window 256，
  全部可被 config 覆写）。
- `examples/analyze_glm5.yaml`：GLM-5.2 示例（GQA 注意力 + MoE FFN
  160 experts top-8 + dense 前缀 + MTP dense 块，`glm5` 路由 GLMProfile）。
- 离线 mock 模型目录：`examples/models/`（deepseek-v3 / v32 / v4 / v41 /
  glm5.2 / qwen2.5-7b-instruct / qwen3.8 / qwen4 / kimi-latest / mixed-dtype，
  仅含 config.json）。

## 子命令

| 命令 | 说明 |
| --- | --- |
| `llmsim analyze -c CFG [-o DIR] [--expand] [--gpu-yaml F] [--cpu-yaml F]` | 完整分析：显存 / 计算 / 吞吐 + 图与 infershape，输出 report 与 graph |
| `llmsim infershape -c CFG [-o DIR] [--expand] [--gpu-yaml F] [--cpu-yaml F]` | 计算图重建 + 形状推断 + JSON/DOT dump（不跑分析） |
| `llmsim list-backends [--gpu-yaml F]` | 列出已知 GPU 后端 |
| `llmsim gen-deploy -c CFG [--framework vllm\|sglang] [--shell -o DIR] [--expand] [--gpu-yaml F] [--cpu-yaml F]` | 生成 vLLM / sglang 启动命令 |

## 目录结构

```
src/llmsim/
├── engine.py                 # SIMEngine：配置装载 → 分析 → 输出编排
├── worker/worker.py          # SIMWorker：profile 构建 + compute/memory 调用
├── cli/main.py               # analyze / infershape / list-backends / gen-deploy
├── comm/quant.py             # QuantSpec（fp8/块量化/layer_dtypes）与 DTYPE_BYTES
├── config/                   # SimConfig/FrameworkConfig… + 内置 yaml
│   ├── config.py             #   并行/硬件/采样/推理/投机解码等配置
│   ├── gpu_backends.yaml     #   GPU 后端目录
│   ├── cpu_scheduler.yaml    #   CPU 调度开销
│   └── calibration.yaml      #   利用率/通信/碎片系数
├── model/
│   ├── resolver.py           # 本地目录 → HF → ModelScope（只下 config.json，按源硬编码实现）
│   ├── metadata.py           # config.json → ModelMeta（架构超参 + quant 解析）
│   ├── registry.py           # Layer/Model 注册中心（layer_type→builder）
│   ├── stats.py              # WeightStats/WeightComponent 聚合
│   ├── modelspec.py          # ModelSpec + weight_stats 派生 + spec dump
│   ├── layers/
│   │   ├── base_layer.py     # BaseLinearLayer（Replicate/Column/QKV/Row 并行）、
│   │   │                     #   NormLayer/RopeLayer/AttentionLayer/MoE…（权重承载 WeightSpec）
│   │   ├── deepseek_layers.py# mla_moe/mla_dense/v4_moe builders + 权重公式
│   │   ├── sparse_layer.py   # 稀疏注意力 indexer 选择段（mqa logits + topk）
│   │   └── compress_layer.py # V4 KV 压缩链（compressor_csa / compressor_hca 共用）
│   ├── operators/            # OperatorSpec 三件套（infer_shapes/flops/memory）
│   └── models/               # ArchProfile：base（解析式，qwen3.8/qwen4/kimi 等）/
│                             #   generic（含 GLMProfile）/ deepseek（V3/V32/V4/V41）
├── graph/
│   ├── ir.py                 # Graph/TensorSpec 三层 IR 装配
│   ├── infershape.py         # 形状推断 / compute_flops_graph / traffic
│   └── dump.py               # graph.json / graph.dot / model.json dump
├── sim/
│   ├── memory.py             # compute_memory（权重/KV/激活/卡片核查）
│   └── compute.py            # compute_estimate（TTFT/TPOT/吞吐/FLOPs）
├── backends/                 # GPUSpec 目录 + CpuOverheadSpec
├── deploy/generator.py       # vLLM/sglang 启动命令生成
└── util/io.py                # yaml/json 读写、报告渲染（report.txt/json/yaml）
```

仓库另有 `docs/`（设计文档）、`examples/test/`（测试辅助示例）、
根目录 `out_*/`（示例输出）。

## 模型架构
https://gitdiagram.com/allinllm/llm_simulator

## 需求映射

| 需求 | 实现 | 说明 |
| --- | --- | --- |
| 1. 部署性能建模 + 并发/优化开关 + 部署命令 | `sim/`（compute/memory）+ `engine.py` + `deploy/` | TTFT/TPOT/吞吐/显存；chunked prefill、TP/PP、投机解码、前缀缓存、量化；含 MoE 稀疏架构激活参数估算；`gen-deploy` 生成启动命令 |
| 2. GPU 后端预设 + CPU 调度开销 | `backends/` + `config/gpu_backends.yaml`、`config/cpu_scheduler.yaml` | 内置 AMD Instinct、NVIDIA 和昇腾 910B，支持 `--gpu-yaml` 自定义 |
| 3. model path + HF/ModelScope 只下 config.json | `model/resolver.py` | 本地目录 → HuggingFace → ModelScope 兜底，按源硬编码只取 config.json |
| 4. wheel 打包 + CLI | `pyproject.toml` + `cli/main.py` | `python -m build` 产 wheel；`llmsim` console script |
| 5-9. 图结构 + infershape + dump + 单卡核查 | `graph/`（ir/infershape/dump） | JSON IR / DOT dump（箭头沿数据流方向、逐层 tensor 命名、折叠展开）；`fits_single` / `cards_needed` 单卡核查 |
| 10. FP8 混合精度权重统计 + DeepSeek 非标准架构 | `model/`（layers/models/stats）+ `sim/` | 分层权重/FLOPs/KV 估算；`[weights]` 报告与 `report.json/yaml` 的 `model.weights`；DeepSeek V3/R1/V3.2/V4/V4.1 与 GLM-5.2 图与 infershape |
| 10b. R1 显式支持 + 激活统计细化 + FP8 精修 + 推理 token | `model/` + `sim/` | R1 路由到 V3；`[activation]` 组件激活细分；fp8 e4m3/e5m2 与 block 校验；reasoning 分段 |
| 11. 三层 IR + 并行/硬件/采样配置 + SP/CP(PCP,DCP)/DP + MoE EP | `graph/ir.py` + `config/config.py` + `sim/` + `deploy/` | `model.json` 分层 dump；sp==tp；world=tp*cp、总卡=world*pp（DP 为整模型副本数，不计入 total_cards）；EP==world；并行语义矩阵落地；新部署 flag |
| 12. 语义层 IR（Graph→ModelSpec→DecodeLayerSpec→LayerSpec） | `model/modelspec.py` + `model/layers/` | `ModelSpec` 装配 embed/decode_layers/lm_head；MLA→fused attn、MoE w13/w2 fused 算子；`lm_head→ParallelLmLayer`（column 并行）；`model.json` 三层层级 dump |
| 13. 逐 weight 混合 dtype | `comm/quant.py` + `model/metadata.py` + `model/stats.py` | `quantization_config.layer_dtypes` 显式声明每 weight 组 dtype（如 attention=bf16、experts=fp8_e4m3），决策序 `fixed 组件恒自身 > layer_dtypes > quant.method`；显式组件为权威 dtype |
| 14. 注册中心 + MoE 全算子校准 | `model/registry.py` + `model/operators/` | Layer/Model 注册中心 + OpRegistry（按 ops_dtype 元数据）；infer 规则下沉到 `OperatorSpec.infer_*` |
| 15/16. LayerSpec 体系 + ops_dtype 归并 + infer 入类 | `model/layers/` + `model/operators/` | LinearLayer 承载 weight 与并行切分；60+ 个细粒度 op_type 归并为 10 类 `ops_dtype`（`matmul/bmm/attention/moe/norm/activation/io/rope/quant/communication`，实例以 `name` 区分）；`infer_shapes/infer_flops/infer_memory` 统一进 `OperatorSpec` |
| 17. 评估从权重取数 | `graph/infershape.py`（compute_flops_graph/memory_traffic_graph）+ `sim/` | FLOPs/访存量按 LayerSpec 携带的 `WeightSpec` 逐算子取数；FLOPs 统一 ×2（MAC→FLOP）；decode 用平均 `kv_len = kv_base + output_tokens/2` |
| 18. 权重承载单一来源（R18） | `model/modelspec.py` + `model/layers/`（WeightSpec.kind） | 权重由 ModelSpec/LayerSpec 承载管理；`ModelSpec.weight_specs()` 聚合全部 `WeightSpec`，`weight_stats` 由 spec 权重派生 `WeightStats`（组件名=规范 kind），无 profile 公式回退 |
| 19. 算子访存量（traffic） | `OperatorSpec.infer_memory` + `graph/infershape.py` | `infer_memory` = 读入 + 读权重（`weight_dims×weight_dtype`）+ 写出字节数；`memory_traffic_graph` 逐算子累计；激活驻留仍走 chunked 估算 |

## 多维并行（TP/PP/DP/CP/EP + MoE EP）

`framework.parallel` 子块配置各并行维度，语义如下（world = tp×cp
（单模型副本切分卡数），总卡数 = world × pp；DP 是整模型副本数，
不改变 total_cards；SP 与 vLLM TP 融合，恒有 `sp == tp`，无独立字段）：

| 维度 | 字段 | 语义 |
| --- | --- | --- |
| TP / SP | `tp_size` | 张量并行；vLLM 中序列并行与 TP 融合 |
| PP | `pp_size` | 流水线并行，按层切分 |
| DP | `dp_size` | 数据并行，整模型副本数（replica），不计入 total_cards |
| CP | `cp_size` + `cp_mode` | 上下文并行：`dcp` 切 KV、`pcp` 切 prefill 块、`none` 关闭 |
| MoE EP | `ep_size` | 专家并行；开启时须覆盖整个并行世界（`ep == world`） |

`analyze` 还会输出 `model.json`——三层层级 IR dump（embed / lm_head / layers，
含 parallel / hardware / sampling 配置快照），文本报告含
`[parallel]` / `[sampling]` / `[activation]` / `[compute]` 段。
示例：`examples/analyze_parallel.yaml`
（TP×DP×DCP 上下文并行 + 采样/硬件配置）与
`examples/analyze_deepseek_v3_ep.yaml`（MoE EP 全 world）。

## 语义层 IR 与注册中心

### 语义层装配与 model.json 层级

profile 依据 `model_type` 自动路由（`model/models/`），语义层装配层级为
**Graph → ModelSpec → DecodeLayerSpec → LayerSpec**：

- `ModelSpec`：`embed` / `decode_layers` / `lm_head` 三大块；
- `DecodeLayerSpec`：单层语义容器（generic dense/moe、`mla_moe`/`mla_dense`/`v4_moe`
  等折叠层型，`num_layers` 记录折叠计数）；
- `LayerSpec`：单个 kernel/权重层（Linear / Norm / Attention / MixtureOfExperts /
  ParallelLmLayer…），`lm_head` 以 `ParallelLmLayer`
  （column 并行、按 TP 切分）呈现。

`analyze` / `infershape` 输出的 `model.json` 按此层级 dump 为
`embed_ops` / `layers[]`（每个 DecodeLayer 的 `operators`）/ `lm_head_ops`，
并附 `dtypes` 汇总与 parallel / hardware / sampling 快照。

### 算子包（model/operators）与 infer 三件套

算子执行单元归于 `model/operators/`：**60+ 个细粒度 op_type 归并为 10 类
`ops_dtype`**（实例以 `name` 区分，细粒度标签保留在 `attrs["op_type"]`，
只读属性 `op_type` 兼容旧 dump/dot/断言）：

| ops_dtype | 实现类 | 默认 dtype | 典型 op_type |
| --- | --- | --- | --- |
| `matmul` | `MatmulOperator` / `QuantMatmulOperator` / `GroupMatmulOperator` / `QuantGroupMatmulOperator` | bf16 | qkv_proj / o_proj / gateup_proj / lm_head / moe_gateup / moe_down（group_matmul / quant_group_matmul 为 MoE 专家分组乘法） |
| `bmm` | `BmmOperator` | bf16 | 双张量 batched 乘法（MLA absorb 等） |
| `attention` | `AttentionOp` | bf16 | fused_attn / attn_mla / sparse_attn（window/ratio/topk 有效上下文 infer-in-class） |
| `moe` | `MoEOp` | fp8 | hash_moe_router 等稀疏路由 |
| `norm` | `NormOp` | bf16 | rmsnorm 等 |
| `activation` | `ActivationOp` | bf16 | silu_mul / gelu / residual_add 等 |
| `io` | `IoOp` | bf16 | embedding / indexer / compressor / csum / hc 等 |
| `rope` | `RotaryEmbeddingOp` | bf16 | 旋转位置编码 |
| `quant` | `QuantOp` | fp8 | act_quant：x → (x_quant, x_scale)（fp8 在线量化） |
| `communication` | `AllReduceOp` / `AllGatherOp` / `SendOp` / `ReceiveOp` / `ReduceScatterOp`（dispatch/combine 为子类） | bf16 | allreduce / allgather / dispatch / combine / reducescatter / send / receive（TP/EP world>1 时插入） |

统一由工厂构造，`OperatorSpec` 三件套 `infer_shapes / infer_flops / infer_memory`
（infershape 驱动器、`compute_flops_graph`、`memory_traffic_graph` 均逐算子调用）：

```python
from llmsim.model.operators import create_operator

op = create_operator("l0_qkv", "matmul", inputs=["p", "w"], outputs=["q"],
                     attrs={"op_type": "qkv_proj", "BT": True,
                            "weight_dims": [768, 128], "weight_dtype": "bf16"})
op.infer_shapes([[2, 64, 128], [768, 128]])        # → [[2, 64, 768]]
op.infer_flops([[2, 64, 128], [768, 128]], {"tokens": 64})  # ×2（MAC→FLOP）
op.infer_memory([[2, 64, 128], [768, 128]], ["bf16", "bf16"],
                [[2, 64, 768]], ["bf16"])          # 访存量（R19）
```

### 注册中心 API

Layer / Model 注册中心在 `model/registry.py`（Op 注册表按 ops_dtype 归属于
`model/operators/base_operator.py`，infer 规则下沉到算子类）：

```python
from llmsim.model.registry import register_layer, register_model
from llmsim.model.operators.base_operator import _op_registry

register_layer("my_layer", builder)   # LayerRegistry：layer_type → builder(meta, tp, li, expand)
register_model(r"myarch.*", MyProfile, family="myarch")
_op_registry.all()                    # ops_dtype → 算子类
```

`infer_shapes` 由 `OperatorSpec.infer_shapes` 逐算子驱动（不再依赖注册表
rule 函数）。

### 权重承载与评估口径（R18 / R19 / 需求 17）

- **权重承载（R18）**：权重由 `LayerSpec` / `ModelSpec` 层级统一承载管理
  （`WeightSpec(name, dims, dtype, kind, active_params, buffer)`）；组件名 =
  规范 kind（`embed/lm_head/layers/mla/dense_ffn/routed_experts/router/mtp/
  indexer/attention/mhc/compressor_csa/compressor_hca`）；`Graph.__post_init__`
  调 `spec.generate_weight_stats(meta)` 生成 `spec.weight_stats` **单一来源**，
  权重显存/FLOPs/激活参数全部由 spec 权重派生。
- **评估从权重取数（需求 17）**：`compute_flops_graph` / `memory_traffic_graph`
  逐算子按 `weight_dims × weight_dtype` 取数；FLOPs 统一 ×2；decode 注意力用
  平均 `kv_len = kv_base + output_tokens // 2`。
- **权重强约束（R21）**：weight 必须挂在 `LayerSpec` 上且被计算算子消费
  （算子 inputs 引用权重名）；禁止只承载权重不出算子的层
  （`_WeightsOnlyLayer` 已删除）。MoE shared expert、MTP、V4
  indexer/mhc/compressor 权重均由真实计算层承载。
- **FP8 在线量化（R20）**：fp8/int8 权重的 `LayerSpec.op_specs` 输出
  `[QuantOp(x → x_quant, x_scale), QuantMatmulOp(x_quant, x_scale,
  weight_quant, weight_scale)]`；块量化权重附 `{weight}_scale` 静态张量
  （按 weight_block_size 粒度）；quant 输出张量 dtype 由 `link_tensors` 落位
  （x_quant=fp8、x_scale=fp32）。MoE 专家保持 gateup/silu/down 三算子，显式
  `act_quant` 时同样插 quant 对。
- **算子访存量（R19）**：`infer_memory` 默认 = 读入 + 写出 +（若有）权重的字节；
  `memory_traffic_graph(g)` 累计为 traffic。激活驻留 `activation_gb` 仍走
  chunked 估算，不被访存量替换。

### 逐 weight 混合 dtype（layer_dtypes）

`quantization_config.layer_dtypes` 显式声明逐 layer/权重组 dtype，未命中项按
`fixed 组件恒自身 > layer_dtypes > quant.method` 决策。显式配置的组件为权威
dtype（不随运行时 quant 重算），`[weights]` 报告与 `model.json.dtypes`
逐分量展示：

```json
"quantization_config": {
  "quant_method": "fp8",
  "layer_dtypes": {"attention": "bf16", "experts": "fp8_e4m3",
                   "embed": "bf16", "lm_head": "bf16"}
}
```

完整可运行示例：`examples/analyze_mixed_dtype.yaml` +
`examples/models/mixed-dtype/config.json`（attention/embed/lm_head 保持 bf16，
仅 MoE experts 用 fp8_e4m3）。

## 权重口径与估算边界

权重统计同时给出两种口径：`active_excl_embed` 不含 embedding / lm_head，
`active_incl_embed` 含 embedding / lm_head；FLOPs 按含 embedding 口径估算，
显存按全量权重（含 MTP 与 scale 开销）估算。报告 `[weights]` 段落和
`report.json` / `report.yaml` 的 `model.weights` 会展示这些字段。

估算只读取模型 `config.json`（含 `quantization_config`），不下载权重；
`framework.quant` 未显式配置时采用 checkpoint 的量化方法，显式配置优先。
DeepSeek 等非标准架构使用内置 profile 的 MLA KV / 注意力公式。

## GPU 规格数值说明

运行 `llmsim list-backends` 查看单卡稠密 BF16、FP8、FP4 峰值（TFLOPS）、
显存带宽（GB/s）和容量（GB）。`-` 表示没有配置该精度的峰值。

- AMD Instinct：`mi300x`、`mi355x`、`mi450x`、`mi455x`。
- NVIDIA：`h20`、`h100`（SXM）、`h200`、`b200`、`b300`、`rubin`（NVL72 单卡）。
- 昇腾：`910b`。

```python
from llmsim.backends import get_gpu
from llmsim.config.gpu import calculate_peak_tflops, calculate_tensor_core_tflops

print(get_gpu("mi455x").effective_tflops("fp4"))  # 40265.3184
print(get_gpu("rubin").effective_tflops("fp8"))   # 17500.0
print(calculate_peak_tflops(256, 4, 2.4, 16, 16, 128, issue_cycles=4))  # MI455X FP4
print(calculate_tensor_core_tflops(132, 4, 1.83, mac_per_core_cycle=512))  # H100 BF16
```

`config/gpu_backends.yaml` 通过 `vendor` + `peak_profile` 引用 `config/gpu/amd.py`
或 `config/gpu/nvidia.py` 的参数。没有可靠指令参数的型号按厂商规格估算。
自定义 `--gpu-yaml` 的 `backends` 替换内置目录；同一条目中显式字段优先于计算配置。
`framework.quant: fp4` 仅用于估算，不等同于 `int4`，也不自动选择部署框架的量化格式。
没有配置 FP4 峰值的后端会报错。

## 模型下载策略

`resolve_model` 优先本地；本地未命中时依次尝试 HuggingFace、ModelScope，
仅下载 `config.json`（按源硬编码实现），据此提取架构超参与参数量，
**不下载全量权重**。离线分析请使用本地模型目录（含 `config.json`）。

## 校准

`load_calibration` 定义于 `sim/memory.py`，读取 `config/calibration.yaml`；
利用率（utilization / pp.util_penalty）、通信（parallel.gather_coef）、前缀缓存
save_ratio、投机 max_speedup、decode_weights_bounded 等系数由 `sim/compute.py`
消费，`sim/memory.py` 使用 fragmentation（kv_frag_ratio / act_overhead_ratio）。
可用真实 benchmark 数据更新以提升准确度。

## 可选依赖说明

- `huggingface_hub` 与 `modelscope` 为 pyproject.toml 主依赖，
  `pip install .` 即会安装；`[hub]` / `[modelscope]` extras 仅附加版本下限。

## 测试

```bash
pip install -e .[dev]   # 先安装 dev extra（pytest 等测试依赖）
python -m pytest
```
