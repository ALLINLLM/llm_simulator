# 算子：形状、计算量、访存量与通信量

[功能索引](../README.md) · [Layer 装配](../layer/README.md) · [Profile 成本模型](../profile/README.md)

Operator 描述一次运算，不需要分配实际张量。**先用小形状验证单次计算，再看报告中的调用次数。** 建图时已经按 TP/EP 切分的维度，不应在 FLOPs 或字节总数外再除一次。

验证算子与硬件的分界时，先比较 `graph.json` 的 `operators[].work`，再比较设备计时。参见[同一张图、两种有效带宽](../../training/labs.md)：HBM 利用率减半会改变访存时间，但不改变 HBM 字节。

## 1. 手算并运行一个 GEMM

输入 `X=[2,64,128]`，权重 `W=[768,128]`，`BT=True` 表示 `Y=X @ W.T`。展平 Batch 和序列得到 M=128、K=128、N=768。

```python
from llmsim.model.operators import create_operator

op = create_operator('l0_qkv', 'matmul', inputs=['x', 'w'], outputs=['y'],
                     attrs={'op_type': 'qkv_proj', 'BT': True,
                            'weight_dims': [768, 128], 'weight_dtype': 'bf16'})
shapes = [[2, 64, 128], [768, 128]]
out = op.infer_shapes(shapes)
assert out == [[2, 64, 768]]
assert op.infer_flops(shapes, ctx={'tokens': 64}) == 25_165_824
assert op.infer_memory(shapes, ['bf16', 'bf16'], out, ['bf16']) == 425_984
```

`FLOPs = 2MKN`，一次乘加记两次操作。HBM 按 BF16 的 2 B/元素计：`2 × (MK + NK + MN) = 425984 B`。权重已作为输入读取，不能再按 `attrs.weight_dims` 叠加一遍。

## 2. 找到正确的实现类

- `name` 是图中实例的名字；`op_type` 是业务语义，例如 `qkv_proj`、`moe_gateup`。
- `kernel` 是执行规则的注册键，例如 `matmul`、`quant_group_matmul`。它不是设备上的实际编译内核名。
- `create_operator(name, ops_dtype, ...)` 先按注册键查找，未命中再由 `_ops_dtype_for` 归类。这里的 `ops_dtype` 不是 `bf16` 等数据类型。传入细粒度名称时要确认归类可用，不能依赖未知名字自动获得正确成本。

| 代码位置 | 代表实现与规则 |
|---|---|
| [矩阵与注意力](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/matrix_operator.py) | `MatmulOperator`、`BmmOperator`、量化/分组变体、`AttentionOp`、`MqaLogitsOperator` 和 mHC 相关运算 |
| [通用算子](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/common_operator.py) | `NormOp`、`ActivationOp`、`QuantOp`、`RotaryEmbeddingOp`、`MoEOp`、`IoOp`；包括 reshape、拼接、索引等语义 |
| [通信](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/communication_operator.py) | `CommOp` 子类分别负责集合通信、专家路由和 PP 点对点传输 |

| 方法 | 返回值及注意事项 |
|---|---|
| `infer_shapes(in_shapes)` | 输出形状列表，顺序应与 `outputs` 一致；单输出也要套外层列表。 |
| `infer_flops(in_shapes, ctx)` | 单次浮点运算量。Attention 的 `query_len` 与 `kv_len` 分开，Decode 的 Query 长度通常为 1。 |
| `infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)` | 本地读写字节。Attention 在副本上裁剪有效 KV，不改图里的形状。 |
| `infer_traffic(...)` | 仅通信算子，签名与 `infer_memory` 相同。返回单卡链路字节，不含启动延迟、折叠层数或块数。 |

量化 GEMM 的输入顺序是 `x_quant, x_scale, weight_quant, weight_scale`，量化专家还带 `topk_ids`。未打包的 MoE 激活只展开一次 Top-K。启用 EP 后，Dispatch 按路由索引分发并记录 `effective_pairs` 和 `allocated_pairs`。两次 GroupMatmul 只用前者作为 `M`，后者是 `[M_alloc, H]` 中的整数容量。B 矩阵和独立专家 Scale 则按[去重命中的专家数](../model/moe.md)计费，无 EP 时也适用。Combine 恢复原请求布局，详见[共享专家池](../parallel/README.md#dp-与-ep-共享专家池)。常规 Attention 的计算代理为 `4 × B × Q × KV有效 × 本地头数 × head_dim`，窗口、压缩率和稀疏 Top-K 可改变有效上下文。索引打分的实际注册键拼作 `mqa_logists`，排查时按代码中的拼写查询。

向量开销是等效 FLOPs，不是硬件指令数。RMSNorm / LayerNorm 每输入元素按 4 / 7 次，Quant 为 3 次；SiLU×门控、GELU、残差加、Softmax 每个结果元素按 5、8、1、5 次，RoPE 每个旋转结果元素按 3 次。Embedding 读取输入 ID 和被索引的词表行，写出对应激活；整张词表是常驻容量，不是每次查表的搬运量。

[算子工作量](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/work.py) 统一读取这些接口、选择执行路径，并按模型给出的调用次数累计。硬件峰值、启动延迟和带宽利用率不属于算子数学公式。

## 3. 链路字节与本地 HBM 不能混算

设组宽为 G，`f=(G−1)/G`，`I` 和 `O` 分别为本地输入、输出有效载荷的字节数。下表为当前估算规则，不是某一通信库的 trace。

| 通信 | 单卡链路流量 | 场景 |
|---|---:|---|
| AllReduce | `2 × I × f` | 行并行部分和合并 |
| AllGather | `O × f` | 恢复分片、词表收集 |
| ReduceScatter | `I × f` | 归约并切分 |
| Dispatch / Combine | 各 `effective_pairs × H × 元素字节 × f` | 跳过路由索引及打包补齐；均衡路由下的单卡平均流量 |
| Send / Receive | `I` / `O` | 两端均有本地耗时，匹配的 PP 边界只给端到端路径计一次 |

```python
from llmsim.model.operators import create_operator

op = create_operator('tp_sum', 'allreduce', attrs={'world_size': 4})
x = [[4, 2048, 3584]]
assert op.infer_traffic(x, ['bf16'], x, ['bf16']) == 88_080_384
```

## 4. 扩展与回归

1. 在对应算子模块继承 [OperatorSpec](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/base_operator.py)，声明唯一的 `kernel`，实现形状、FLOPs 和必要的访存逻辑；通信子类还要实现 `infer_traffic`。
2. 确保模块被导入，类定义时自动注册。同名键会覆盖旧实现。若增加新的语义别名，还需检查 `_ops_dtype_for` 分类及 [Layer](../layer/README.md) 生成的输入顺序。
3. 更新 [算子归类](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/work.py) 或校准项时，用最小手算例对比 `infer_*`、图汇总和 Excel；纯视图、零 FLOPs 算子也可能有访存或通信成本。

```bash
pytest -q tests/test_operator_base.py tests/test_quant_ops.py tests/test_comm_operators.py tests/test_infershape_moe_all.py
```
