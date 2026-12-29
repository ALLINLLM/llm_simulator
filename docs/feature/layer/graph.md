# 图导出与 Shape 排错

[功能索引](../README.md) · [Layer](README.md) · [算子接口](../operator/README.md)

要查“谁生产了这个张量”，读 `graph.json`；要查“这个算子属于哪一层、重复几次”，读 `model.json`；要查“模拟执行了几次、耗时多久”，读 `profile.xlsx` 的调用次数和算子耗时列。

对照硬件时，`model.json.hardware` 与 `report.json` 的 `compute.hardware` 应一致，含设备键、CPU、硬件标定与带宽覆盖。设备表峰值另见 `report.json` 的 `gpu`。`graph.json` 记录模型工作量，不包含逐算子的设备时间。

## 1. 导出两种视图

```bash
llmsim infershape -c examples/analyze_qwen.yaml -o out/graph/expanded --expand
llmsim analyze -c examples/analyze_qwen.yaml -o out/graph/folded
```

| 产物 | 来源 | 关键字段 |
|---|---|---|
| `graph.json` | `infershape`、有图的 `analyze` | `expanded`、`tp_size`、`operators[]`、`tensors`、`issues` |
| `graph.dot` | 同上 | 用 Graphviz 表示的算子依赖。先看折叠图，大图可通过 JSON 按层过滤。 |
| `model.json` | **仅有图的 `analyze`** | `embed_ops`、`layers[].operators`、`lm_head_ops`、`dtypes` 以及 `parallel`、`hardware`、`sampling` 快照 |
| `profile.xlsx` | `profile` | 读取各步骤的模型图（包括 SP、CP 和 PP），展示实际计费次数 |

`--expand` 展开模型逻辑层，不展开每个生成 token，也不等于真实框架的 kernel trace。CLI 对所有有图场景导出首个 Prefill 批次的首块（`phase: prefill`）。Batch 是该步最忙副本的请求数，不是全局并发。后续分块和 Decode 另建独立阶段图；对比 Profile 时要匹配同一阶段、块宽、历史 KV 和重复次数。

`graph.json` 的 `execution` 标识本步上下文。成功推图后，`operators[].work` 直接导出模型的 `calls`、`flops`、`hbm`、`wire` 和 `accounted_wire`（PP 去重）。工作量含折叠层数与同形块的 `repeats`，Shape 仍是单次值。仅导出结构或存在推图问题时不附 `work`，不能将缺失值当作零。

### 比较同一模型的 Prefill 和 Decode 头数

在 `graph.json` 中查看主 Attention 的 `attrs`：`projection_tp_size` 和 `projection_num_heads` 分别是投影组宽和每卡投影头数，`prefill_num_heads` 和 `decode_num_heads` 是两阶段计算头数，`num_heads` 与 `head_parallel_size` 对应当前阶段。也可在 Python 中创建独立视图：

```python
from llmsim.config import FrameworkConfig
from llmsim.model.execution import infer_shapes
from llmsim.model.models.base import create_archprofile_obj
from llmsim.model.metadata import load_meta, resolve_model

meta = load_meta(resolve_model('examples/models/deepseek-v3', sources=('local',)))
fw = FrameworkConfig(tp_size=8, dcp_size=4)
base = create_archprofile_obj(meta, fw).graph
for prefill in (True, False):
    graph = base.for_phase(prefill=prefill)
    assert not infer_shapes(graph, batch=1, seq=2048 if prefill else 1)
    attn = next(op for op in graph.operators if op.kernel == 'attention')
    print(attn.attrs['num_heads'], graph.tensor(attn.inputs[0]).shape)
```

预期 Prefill 为 `16 [1, 2048, 9216]`，Decode 为 `64 [1, 1, 36864]`。本例 Decode 中 `dcp_q_gather` 扩头，Attention 产生局部输出和 LSE，再由 `dcp_lse_gather` 与 `dcp_output_scatter` 恢复投影布局。只需要本地切片时才保留零成本的布局视图。`compute_flops_graph`、`graph_flops_by_kind` 和 `memory_traffic_graph` 的 `kv_len` 接受**全局** Decode 历史长度，由图估算入口按 DCP 分片，不要提前除一次。

**检查 PCP 的顺序**：`infer_shapes(..., seq=...)` 传全局块长，不提前除 PCP。`input_ids` 保留全局有效长度，`x_pos` 对应最长 rank 的本地位置数。[布局展开](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/context.py) 在 QKV 前插入 `context_shard`，`context_kv_layout` 恢复有效 KV 长度；SGLang 的 `ffn_input_layout` / `ffn_output_layout` 在普通 TP FFN 前后切换行布局。例如长度 17、SGLang PCP2，QKV、Attention、O 是 9 行，K/V 可见 17 行，FFN 为 17 行，回到残差流仍为 9 行。Decode 不切分当前单行查询；`context_kv_layout` 则按本步可见的历史长度建图。切换 `attention_tp_size` 会改变权重和 Scale，必须重建模型，不能只切换 `for_phase()`。

## 2. 定位一条投影的输入输出

执行上面的两条命令后：

```python
import json
from pathlib import Path

root = Path('out/graph')
g = json.loads((root / 'expanded/graph.json').read_text())
assert g['expanded'] and not [i for i in g['issues'] if i['level'] == 'error']
ops = [o for o in g['operators'] if o['op_type'] == 'qkv_proj']
assert len(ops) == 28
op = ops[0]
print(op['layer'], op['name'], op['attrs'])
for item in op['inputs'] + op['outputs']:
    t = g['tensors'][item['name']]
    print(item['name'], t['shape'], t['dtype'], t['producer'], t['consumers'][:3])
```

`operators[].inputs` 和 `outputs` 是含名称、形状和 dtype 的对象列表，不是纯字符串数组。`tensors` 以张量名为键。静态权重和外部输入可以没有生产者；重复层共享张量名时，使用展开图复核依赖。`model.json` 中的 `dtypes` 是权重映射，不是所有激活的精度列表。

## 3. 遇到错误时按顺序处理

1. **没有图**：在 `report.json` 中确认模型类。`BaseArchProfile` 是解析路径，`infershape` 返回 1 属预期行为。不要拿其他目录的旧图代替。
2. **没有生成 `model.json`**：检查是否只运行了 `infershape`。换用 `analyze`；若需逐层语义视图，添加 `--expand`。
3. **形状错误**：先读 `issues` 中第一个 `level=error` 的 `op` 与 `message`，再查前驱。后续空形状可能只是连锁反应。若在建图前已抛错，则先检查模型必填项和并行校验。
4. **GEMM 内维不匹配**：检查 `BT`、输入末维、权重是否已被 TP 切分。量化矩阵乘的权重位于第三个输入，不要把 `x_scale` 当作权重。
5. **通信数量不符**：TP/EP/PP/SP/CP 通信全部来自阶段图，Profile 不补节点。对比前先确认阶段、批量和当前块长一致。手算单次工作量时考虑 `num_layers` 和 `repeats`，`work` 与 `profile.xlsx` 已乘调用次数，不要再乘。

相关源码：[图装配](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/ir.py) · [形状驱动](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/inference.py) · [导出](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/graph/dump.py) · [命令输出分支](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/engine.py)。

```bash
pytest -q tests/test_ir.py tests/test_ir_assembly.py tests/test_infershape.py tests/test_dump.py tests/test_dot_dedup.py
```
