# Layer：把模型结构展开为算子

[功能索引](../README.md) · [模型](../model/README.md) · [算子](../operator/README.md) · [图导出](graph.md)

`llmsim` 中的 Layer 是**描述计算结构的模板**，不是执行张量计算的 PyTorch 模块。它决定有哪些权重、如何分片、按什么顺序调用算子以及在哪些边界通信。一个 Layer 可以展开为多个 Operator。

层模板不读取设备目录。保持模型、并行和负载不变，仅切换 HBM 利用率，层内算子与形状应保持一致；可用[教学卡对照实验](../../training/labs.md)检查。

## 1. 先从一层的输出看起

```bash
llmsim analyze -c examples/analyze_qwen.yaml -o out/layer/qwen
```

```python
import json
from pathlib import Path

spec = json.loads(Path('out/layer/qwen/model.json').read_text())
for layer in spec['layers']:
    print(layer['name'], layer['layer_type'], layer['num_layers'],
          [op['op_type'] for op in layer['operators'][:6]])
assert sum(layer['num_layers'] for layer in spec['layers']) == 28
```

以这个 28 层 Qwen 为例，PP=4 时每段承担 7 层。默认折叠图用 `num_layers` 表示重复次数，并在段边界拆分。看到 4 个层块不等于模型只有 4 层。带 MTP 或异构层调度的其他模型应结合 `layer_type` 分别核对。

| 对象 | 职责 | 从哪里查 |
|---|---|---|
| `Graph` | 持有模型元数据、并行切分信息与 `spec`，提供算子顺序和张量映射 | [ir.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/ir.py) |
| `ModelSpec` | 组织 `embed`、`decode_layers`、`lm_head`，绑定静态张量并调用权重统计 | [spec.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/spec.py) |
| `execution_layout` | 按阶段把 PCP/DCP 集合通信、缓存和候选合并接入真实张量边 | [context.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/context.py) |
| `partition_stages` | 拆分 PP 层块，连接上一段的输出流和下一段的入口，区分同名激活 | [pipeline.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/pipeline.py) |
| `SequenceLayout` | 在本次展开的算子组上匹配 TP AllReduce 与相邻 Norm，插入实际 RS/AG 和残差视图，不修改共享层或静态权重 | [sequence.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/sequence.py) · [SP 算例](../parallel/README.md#sp看局部布局是否恢复) |
| `DecodeLayerSpec` | 持有一个逻辑层或同构重复层块的 `sub_layers`、`layer_type`、`num_layers` | [core.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/core.py) |
| `LayerSpec` | 为具体操作绑定激活、权重、输出和并行语义；`op_specs()` 返回有序算子列表 | 同上 |
| `WeightSpec` / `ParallelSpec` | 分别描述权重维度、精度、Scale、激活参数及分片轴、通信类型和组宽 | 同上 |

这里的 `decode_layers` 指模型主干层，Prefill 和 Decode 都会经过，而非只在 Decode 阶段执行。

### 按层职责定位实现

| 功能 | 源码 |
|---|---|
| 权重与 Scale 分片、层规格、归一化 | [core.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/core.py) |
| 复制、行/列并行与 QKV 按头切分 | [linear.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/linear.py) |
| 词表分片、Embedding 与 LM Head | [embedding.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/embedding.py) |
| RoPE 与 Attention 的阶段视图 | [attention.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/attention.py) |
| 路由、Dispatch、专家投影和 Combine | [moe.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/moe.py) |
| 通用 Dense / MoE 共享的 Attention 前缀、残差流和 FFN 模板 | [decoder.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/decoder.py) |

DeepSeek 的 [MLA](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/mla.py) 和 [V4 Decoder](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/v4.py) 分别注册层模板。V3.2 和 V4 CSA 的索引投影在 [indexer.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/indexer.py)，滑窗、压缩 KV 和分组输出投影在 [v4_sparse.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/v4_sparse.py)，多通道残差在 [mhc.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/mhc.py)。[输入输出和 MTP](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/endpoints.py) 提供子层，由 Model 决定整模顺序。通用层从 `llmsim.model.layers` 导入，专用层从 `llmsim.model.layers.deepseek` 导入。

## 2. 用 Python 对照列切分与行切分

当前线性层把权重按 `[N, K]` 存储，用 `BT=True` 表示计算 `X @ W.T`。列并行切输出维 N，行并行切输入维 K。以下是两个**相互独立**的 TP=2 例子：

```python
from llmsim.model.structure import ParallelConfig
from llmsim.model.layers import (
    ColumnParallelLinearLayer, RowParallelLinearLayer, WeightSpec,
)

for cls, kind in [(ColumnParallelLinearLayer, 'gateup_proj'),
                  (RowParallelLinearLayer, 'down_proj')]:
    weight = WeightSpec('proj.weight', [768, 128], dtype='bf16', kind='mlp')
    layer = cls('proj', inputs=['x'], outputs=['y'], op_type=kind,
                weight=weight, parallel=ParallelConfig(tp_size=2))
    print(cls.__name__, weight.dims, [op.kernel for op in layer.op_specs()])
```

| 类型 | 本地权重 | 所需本地输入尾维 | 本地运算结果 |
|---|---|---:|---|
| Column | `[384,128]` | 128 | `matmul` 产生宽度 384 的输出分片 |
| Row | `[768,64]` | 64 | `matmul` 产生宽度 768 的部分和，再 `allreduce` |

构造器会原地改写 `WeightSpec.dims` 和适用的 `scale_dims`。每次试验都从未切分的权重对象开始，不要将上一次的分片再次传入构造器。

## 3. 常见 Layer 如何展开

- `ReplicateLinearLayer` 保留完整投影；`QKVColumnParallelLinearLayer` 分别处理 Q/K/V 的头分片。QKV、MLA 的 Q_B/吸收矩阵及 O 使用 `attention_tp_size`，普通 FFN 使用 `tp_size`。GQA 的 Attention TP 大于 KV 头数时，KV 头需要复制，不能只把拼接宽度除以 TP。
- `VocabEmbeddingLayer` 切分词表并汇合本地查表结果。`ParallelLmLayer` 先用 `index_array` 取采样位置，再执行本地词表投影，最后收集词表 logits。这与 PCP 的隐藏状态恢复不是同一操作。
- `NormLayer`、`RopeLayer`、`AttentionLayer` 组织归一化、旋转位置编码和注意力。`MixtureOfExpertsLayer` 组织路由、Top-K、专家分组矩阵乘、激活和汇合；启用 EP 时还包含 Dispatch / Combine。
- 量化线性层通常从一次矩阵乘变为 `quant → quant_matmul`；量化 MoE 用 `quant_group_matmul`，额外消费路由索引。`act_quant=None` 按权重判断，空字符串关闭在线量化。FP8 Scale 的处理见[显存与量化](../model/memory-quantization.md)。
- [DeepSeek 模板](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/layers/deepseek) 还会组合 [索引器](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/sparse_layer.py) 与 [压缩层](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/compress_layer.py)。应按实际层类型核对，而非要求每层都含索引器。

### V4 / V4.1 滑窗的生产者与消费者

滑窗、CSA、HCA 都先走 [同一条 Q/K 路径](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/v4_sparse.py)。省略层和 PP 前缀、后缀后，`mla_swa_rotary` 分别旋转 `mla_q_mh_normr` 与 `mla_kvr`。`concat_q` 把未旋转部分 `mla_q_mh_normn` 和旋转结果 `mla_q_mh_normr_o` 拼成 `q_3d`。RoPE 输入输出同形同精度，单看 Shape、FLOPs 或 HBM 都发现不了绕过 RoPE 的错误。

每个块只有一个 `swa_concat_k`，将 `mla_kvn` 和 `mla_kvr_o` 拼成 `swa_k`。窗口 Top-K 与注意力共享它；注意力的 K/V 两个输入槽复用同一张量，Decode 经 `context_kv_layout` 恢复历史视图。检查时要数算子列表，不能只查按名字索引的 `producer`。BF16 拼接一次读、写各一个完整宽度，单层 HBM 为 `2 × B × 当前本地查询行数 × head_dim × 2` 字节，不按历史 KV 长度计。[回归测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_v4_sparse.py) 同时检查折叠与展开的阶段图和逻辑调用次数。

## 4. 增加或调整 Layer

1. 如果已有算子能表达新结构，在 `LayerSpec.op_specs()` 或层构造器中组合现有算子。只有新增计算语义才需要实现[新的 Operator](../operator/README.md)。
2. 在 `WeightSpec` 中写全局维度、`kind`、`dtype`，按需要设置 `active_params`、`buffer` 和 `bind_scale`。参数权重要作为计算算子的输入；位置表等非参数用 `buffer=True` 标明。避免只登记参数而没有算子消费。
3. 参考 `@register_layer('dense')` 注册新的构造器，并在相应架构的 `generic_model_spec` 中选择它。通用构造器使用 `(meta, parallel, li, expand)`；DeepSeek 路径还可能传入输入流或层调度。**注册本身不会改变现有模型。**
4. 分别验证 TP=1 和多卡、折叠和展开、带量化和不带量化。对比权重总量、层调用次数、上下游形状与 PP 边界数，不要只检查有无异常。

源码：[Layer 注册表](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/registry.py) · [通用模型装配](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/generic.py)。

```bash
pytest -q tests/test_layers_spec.py tests/test_layers_model.py tests/test_moe_layer.py tests/test_weight_carrying_rule.py tests/test_deepseek_layers.py
```
