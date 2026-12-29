# 显存预算、权重统计与量化

[功能索引](../README.md) · [模型](README.md) · [Profile](../profile/README.md)

**显存容量回答“放不放得下”，HBM 流量回答“执行时要搬多少数据”。** 同一块权重可以常驻一次、在多个步骤中被反复读取。不能把 Excel 的 `HBM 字节` 加起来当作显存需求。MoE 权重按所有专家槽位驻留，但单次 GEMM 仅读取预计命中的专家，见 [MoE 建模与手算](moe.md)。

[容量实验](../../training/labs.md)把同一 V3 场景的预留长度从 163,840 改为 8192。对比时区分 `framework.max_model_len`（服务合同）、策略文件的 `fragmentation.kv_frag_ratio`（碎片假设）和硬件目录的 `vram_per_card_gb`（设备容量）。修改 `hardware.calib_yaml` 中的 HBM 利用率只改变访存时间。

## 1. 读取单卡报告

```bash
llmsim analyze -c examples/analyze_mixed_dtype.yaml -o out/memory/mixed
```

```python
import json
from pathlib import Path

report = json.loads(Path('out/memory/mixed/report.json').read_text())
m = report['memory']
parts = ['weights_gb', 'kv_cache_gb', 'activation_gb', 'overhead_gb']
print({k: round(m[k], 4) for k in parts})
assert abs(sum(m[k] for k in parts) - m['total_gb']) < 1e-6
print('单卡可容纳:', m['fits_single'], '容量 GB:', m['vram_per_card_gb'])
for c in report['model']['weights']['components']:
    print(c['name'], c['dtype'], c['params'], c['scale_bytes'])
```

| 字段 | 当前估算方式 |
|---|---|
| `weights_gb` | 全量常驻权重及 Scale。图模型在建图时已经切分 TP/EP，只再按 PP 平摊；解析模型按 TP 分摊普通组件，路由专家有 EP 时改按 EP 分摊，再按 Attention TP 修正 QKV/O 矩阵和 Scale 的副本开销，最后按 PP 分摊。 |
| `kv_cache_gb` | 每卡每 token KV 字节 × `ceil(max_model_len / DCP)` × `max_num_seqs` × `beam_width`，再除 $10^9$。按最大容量预留，不是平均 Decode 步的活跃 KV。 |
| `activation_gb` | 用分块窗口与 token 预算中的较小值（关闭分块时只取预算）、隐藏维度、层数、精度和激活系数估算，考虑 PP、整图 PCP 分片及适用的 SP 比例。SGLang 普通 TP FFN 需要全长输入，因此不把整个激活预算除以 PCP。不是逐张量生命周期峰值。 |
| `overhead_gb` | 当前按 KV 容量乘 `fragmentation.kv_frag_ratio` 估计，不包含所有运行库和临时工作区。 |
| `traffic_gb` | 单请求图的访存量估计，不加入上述容量和。与按实际 Batch、历史 KV 和重复次数计算的 Profile 不同。 |

[激活估算](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/statistics/capacity.py) 在容量窗口上重新检查真实布局。只有图中存在 `ReduceScatter → Norm → AllGather` 区间才启用 SP 折扣：`(1 − f) + f / 实际组宽`，其中 `f` 来自 `fragmentation.sp_activation_fraction`。没有匹配、未达到阈值或无图时，`per_card_detail.sp_size=1`，不给折扣。`activation_peak_bytes` 保留阶段图参数，以便后续按张量生命周期估算峰值。`ParallelConfig.kv_rows` 统一用于容量和 Decode 历史分片。

`total_gb <= vram_per_card_gb` 时 `fits_single` 才为真。`cards_needed` 是含 DP 的部署卡数粗略下界（单副本容量与拓扑下界取大后乘 DP）；`per_card_detail.total_cards` 仍是单副本卡数。该下界不是能直接采用的 TP 数。仅增加 DP 不会缩小每卡权重；跨 DP 共享专家池时，增大 EP 可以减少每卡常驻的专家数。PP 分层不均、首尾大词表、缓存页和通信工作区都会影响实际峰值，部署需留余量。

## 2. 手算 KV 的数量级

典型 GQA 模型令 $L$ 为层数、$H_{KV}$ 为 KV 头数、$D$ 为头维、$s$ 为每元素字节数。可整分时，每卡每 token 的 KV 字节近似：

$$
K=2\times(L/PP)\times\max(1,H_{KV}/TP_{attn})\times D\times s
$$

`2` 代表 K 和 V。以本地 Qwen2.5 的 28 层、4 个 KV 头、128 头维、BF16 为例，TP=2、PP=2 时每卡每 token 为 14,336 B。`max_model_len=8192`、`max_num_seqs=64`、DCP=1、beam=1 时，KV 约为 **7.516 GB/卡**。这里不含碎片和权重。

- DeepSeek V3 MLA 的潜向量与 RoPE 分量按 `(kv_lora_rank + qk_rope_head_dim) × L × s / PP` 计，不再按 TP 切潜向量；V3.2 还包含索引器 K。V4 系按层调度累加，不能直接套用上式。
- `analyze` 缺省 `max_model_len` 时按模型最大位置长度预留；`search` 未指定时按负载所需长度设置。比较两者请显式设同一上限。单独启用 SP 或 PCP 不会把持久 KV 除以 SP 或 PCP。

## 3. 区分三类精度

模型量化的统一入口是 `from llmsim.model.metadata import QuantSpec, DTYPE_BYTES`。由 [QuantSpec](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/quant.py) 解析 checkpoint 配置、确定运行时 Scale 精度并估算字节数。[dtypes.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/dtypes.py) 维护单元素字节表、组件精度优先级，以及“支持块 Scale”和“默认插入激活量化”两组不同的精度。例如 INT4 属于前者但不属于后者。

实际权重及 Scale 的轴切分在 [WeightSpec](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/core.py)，在线 Quant 算子的 Shape、FLOPs 和访存在 [通用算子](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/common_operator.py)。

1. **模型及权重组**：见 [混合精度 config.json](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/models/mixed-dtype/config.json)。`quantization_config.layer_dtypes` 可设 `attention`、`mlp`、`experts`、`embed`、`lm_head` 等。专家显式组配置优先于 `expert_dtype`，否则使用构造器默认。固定和显式组件不因运行时设置统一重算。
2. **场景默认精度**：`framework.quant` 接受 `bf16`、`fp16`、`fp8`、`fp4`、`int8`、`int4`。省略时以模型量化方法为准。它不是 checkpoint 转换工具，不能保证逐张量均变为该精度。查看 `model.json.dtypes` 和明细中的实际输入。
3. **计费精度**：选择矩阵或向量算力档位。`fp8_e4m3` 和 `fp8_e5m2` 共用 FP8 峰值，Scale 用 FP32 并不让 GEMM 改按 FP32 计时。细节见 [Profile](../profile/README.md)。

对 FP8 权重 `[1536, 7168]`、块 `[128, 128]`，Scale 形状是 `[12, 56]`。即使 checkpoint 标记 `scale_fmt: ue8m0`，本项目仍按运行时 FP32 Scale 计 `12 × 56 × 4 = 2688 B`。未给出块粒度时不虚构块数。组件总显存按参数数目近似块数，矩阵不对齐时与逐维向上取整的流量可有差异。FP4 容量公式另按每 32 个参数附加 1 B Scale。

`model.weights` 的 `total_params`（含 MTP）、`main_params`（不含 MTP）、激活量与组件 `params`、`bytes`、`scale_bytes` 均为全模型口径，不随 TP/EP 切分变化。`active_excl_embed` 只扣除输入 embedding，保留 LM head；`active_incl_embed` 包含二者。

图模型的组件 `card_params` 和 `card_scale_bytes` 则是 TP/EP 切分后、PP 平摊前的本地量，包含 KV 复制和专家补齐；解析模型不生成分片张量，`card_params` 为 `null`。看实际布局下的单卡容量估算应读取 `memory.weights_gb`，不要将全量参数简单除以卡数。

## 4. 显存超限的排查顺序

- 权重占主导：检查量化、TP/PP 和专家切分，重新建图；仅增加 DP 无效。
- KV 占主导：检查 `max_model_len`、`max_num_seqs`、beam 和合法的 DCP 组。不能为了通过检查把上下文预算降至业务需求以下。
- 激活占主导：比较不同 chunk 大小与 SP 阈值，并检查 [PP 延迟影响](../parallel/README.md)。

源码：[memory.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/memory.py) · [weights.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/statistics/weights.py) · [quant.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/quant.py)。回归：`pytest -q tests/test_memory.py tests/test_stats.py tests/test_quant.py tests/test_mixed_dtype_weights.py`。
