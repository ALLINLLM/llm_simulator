# 模型：从 config.json 到架构实现

[功能索引](../README.md) · [MoE 建模设计](moe.md) · [显存与量化](memory-quantization.md) · [Layer](../layer/README.md)

模型入口只读取超参数，不读取实际张量值。首先确认路由到哪个架构类：这决定是否有算子图、采用哪种 KV 公式，以及哪些输出可用。

[硬件选择](../backend/README.md)和模型路由相互独立。换卡不会把解析模型变成有图模型；例如[课堂中的 Kimi 场景](../../training/labs.md)既无图又超容，应分别检查模型路径和容量。

## 模型代码目录

模型根目录只保留包入口。按需要修改的行为定位文件，避免在不同模块重复定义同一套规则。

| 目录 | 负责什么 | 常用入口 |
| --- | --- | --- |
| [metadata](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/metadata) | 找到配置文件、解析架构字段、定义模型属性与组件精度 | `resolve_model`、`load_meta`、`ModelMeta`、`QuantSpec` |
| [structure](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/structure) | 模型与图的结构定义、注册表、并行拓扑和约束 | `ModelSpec`、`Graph`、`TensorSpec`、`ParallelConfig` |
| [models](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/models) | 根据架构选择和装配整模，提供模型专用规则与无图解析路径 | `get_profile`、`ArchProfile` |
| [layers](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/layers) | 层模板、权重分片和算子连接；[parallel](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/layers/parallel) 专门处理 CP、PP、SP 的图变换 | `LayerSpec`、`DecodeLayerSpec`、`SequenceLayout` |
| [operators](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/operators) | 单算子的形状、精度、路由、计算量、访存和通信量 | `OperatorSpec`、`OperatorWork` |
| [execution](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/execution) | 阶段模型、执行上下文、形状推断和结构校验 | `PhaseModel`、`ExecutionContext`、`execution_graph`、`infer_shapes` |
| [statistics](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/statistics) | 权重与 Scale、图节点计数、工作量、显存容量 | `WeightStats`、`operator_stats`、`ModelWork`、`model_capacity` |

例如，改 **DCP 的合法组宽** 看 [structure/parallel.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/parallel.py)，改 **DCP 通信插入位置** 看 [layers/parallel/context.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/parallel/context.py)，改 **单次链路字节** 看 [通信算子](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/communication_operator.py)，改 **重复调用计数** 看 [statistics/graph.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/statistics/graph.py)。`llmsim.graph.dump` 只负责导出。

## 从一次调度到模型统计

[调度器](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/workload.py) 给出本批请求、分块、累计 KV、重复次数及池内有效请求数。[ExecutionContext](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/context.py) 区分全局有效宽度 `width`、普通 GEMM 序长 `seq`、全局历史 `global_kv` 和阶段可见 `kv`。进入模型前不要手动除以 PCP 或 DCP。

1. [ArchProfile](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/base.py) 在 Worker 初始化期间物化独立的 `Prefill` 与 `Decode` [PhaseModel](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/phase.py)。阶段拓扑、Attention 头布局以及 CP/SP/PP 节点在模型构建时确定；阶段间共享模型语义，但当 TP/EP/PP 不同时分别生成权重分片，不共享运行时 shape、路由结果或边界状态。
2. [PhaseModel.bind_step()](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/phase.py) 只绑定一次执行上下文中的 batch、query width、累计 KV 和专家池负载。[execution_graph](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/execution/inference.py) 返回固定阶段的一次执行视图；`operator_stats(view)` 为每个节点生成不可变的 [OperatorWork](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/operators/work.py)。单次形状不乘次数；FLOPs、HBM、链路字节已经包含折叠层和同形分块的次数。
3. [ModelWork](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/statistics/work.py) 聚合未校准工作量。`local_wire` 统计两端，`wire` 对 PP 配对去重。[model_capacity()](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/statistics/capacity.py) 另算单卡常驻容量。Profile、Sim 和 Search 不允许改图、覆盖公式或重算分片。无图模型保留解析近似，不生成虚构的逐算子记录。

回归：[同一步模型与报表的逐项核对](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_model_execution.py)。

## 1. 用本地配置确认路由

```bash
llmsim analyze -c examples/analyze_qwen.yaml -o out/models/qwen
llmsim analyze -c examples/analyze_qwen3_8.yaml -o out/models/analytic
```

第一个例子有 `model.json` 和 `graph.json`；第二个为解析模型，只有报告三件套。两者使用不同目录，避免误读旧图。也可直接在 Python 中查看路由，不访问远端：

```python
from llmsim.model.metadata import resolve_model, load_meta

for name in ('qwen2.5-7b-instruct', 'deepseek-v32', 'qwen3.8'):
    resolved = resolve_model('examples/models/' + name, sources=('local',))
    meta = load_meta(resolved)
    print(name, meta.model_profile_cls.__name__, meta.num_hidden_layers, meta.dtype)
```

三个内置配置应分别得到 `GenericProfile / 28 / bf16`、`V32Profile / 61 / fp8`、`BaseArchProfile / 40 / fp8`。**GenericProfile 有图，BaseArchProfile 没有图。**

## 2. 接入其他模型

复制 [Qwen 示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_qwen.yaml)，将 `model` 换成本地模型目录或其中的 `config.json`。CLI 从当前工作目录解析相对路径；本地未命中时会尝试 Hugging Face、ModelScope 的仓库 ID，只取配置文件。需要严格限制为本地来源时使用上面的 `sources=('local',)` 并预先检查文件路径。

[元数据解析](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/parser.py) 的基础必填项如下。满足这四项仅代表可以解析基础维度，专用架构还需要自己的字段。

| 字段 | 允许的别名 | 含义 |
| --- | --- | --- |
| `num_hidden_layers` | `n_layer` | Transformer 层数 |
| `hidden_size` | `n_embd`、`d_model` | 隐藏维度 |
| `num_attention_heads` | `n_head` | Q 头数 |
| `vocab_size` | `n_vocab` | 词表大小 |

缺少 `num_key_value_heads` 时按 Q 头数处理；`head_dim` 默认 `hidden_size // num_attention_heads`，`intermediate_size` 默认 `4 × hidden_size`，`max_position_embeddings` 默认 2048。实际是 GQA、MLA 或长上下文模型时，应核对真实配置，不要依赖通用默认值。

## 3. 架构与样例

| 路由 | 结构与关注点 | 示例 |
| --- | --- | --- |
| `GenericProfile` | 通用 Dense/MoE、MHA/GQA。未命中专用规则也会落在这里，并不保证忠实重建未知架构。 | [Qwen2.5](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_qwen.yaml) |
| `V3Profile` | MLA 潜向量、RoPE、Dense 前缀和 MoE。`deepseek_r1` / `deepseek_r1_flash` 复用 V3，可通过 `framework.sampling.reasoning_tokens` 模拟推理前缀。 | [V3](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v3.yaml)、[EP](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v3_ep.yaml) |
| `V32Profile` | 增加索引器 K、MQA 打分和 Top-K 稀疏检索；额外检查 `index_head_dim`、`index_n_heads`、`index_topk`。 | [V3.2](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v32.yaml)、[CP](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_cp.yaml) |
| `V4Profile` / `V41Profile` | 根据层调度区分滑窗、压缩及高压缩注意力。核对 `layer_types`、`compress_rates`、`sliding_window` 和专家精度。 | [V4 本地配置](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/models/deepseek-v4/config.json)、[V4.1](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v41.yaml) |
| `GLMProfile` | 通用 GQA / MoE 路径并补充模型特有的 MTP 结构。 | [GLM-5.2](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_glm5.yaml) |
| `BaseArchProfile` | 由超参估算参数量、KV 与 FLOPs；没有逐算子拓扑。 | [Qwen3.8](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_qwen3_8.yaml)、[Qwen4](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_qwen4.yaml)、[Kimi](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_kimi.yaml) |

V4 的 [示例 YAML](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v4.yaml) 默认是远端模型 ID；本地验证应改用 `model: examples/models/deepseek-v4`。内置配置是模拟样例，不表示真实 checkpoint 或对应推理引擎已经验证。

V4/V4.1 [折叠建图](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/deepseek.py) 按 `(layer_types[i], mlp_layer_types[i])` 的组合计次，保留组合首次出现的顺序。同一种注意力有多种 MLP 时，[层模板](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/layers/deepseek/v4.py) 用 MLP 后缀区分块、算子、激活和权重，`layer_type` 仍表示注意力类型。默认 V4 的 30 层 CSA 分为 1 层哈希路由和 29 层普通 MoE；V4.1 的 3 层哈希路由都在滑窗前缀。两个本地样例每步都应执行 3 次 `hash_moe_router` 和 58 次专家 Top-K。按 `work.calls` 汇总，排除窗口和索引器的 Top-K，不能直接数 PP 分段后的节点行数。见[阶段图回归](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_v4_sparse.py)。

## 4. 验证模型是否被正确表达

1. 在 `analyze` 终端输出核查模型类型、架构 Profile、层数、注意力头和量化配置；需要机器可读报告时使用 `profile` 或在调用 API 时读取分析结果对象。
2. 有图时分别检查 `prefill/model.json`、`decode/model.json` 的层类型、重复次数和 `dtypes`，并在对应阶段的 `graph.json` 检查实际分片和 `issues`。详见[图导出](../layer/graph.md)。
3. MoE 模型还要核对 `num_experts_per_tok` 与路由专家总数，不能把全量专家都当作每 token 激活，也不能只给激活专家预留显存。
4. 若 `infershape` 报无图，先看路由。解析模型可使用 `analyze`、`search`；`profile` 会注明无图，不会凭空补齐热点。

## 5. 新增架构的入口

[注册表](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/structure/registry.py) 先匹配小写 `model_type`，未识别时再匹配 `architectures` 的首个类名（也接受单个字符串），最后使用 `.*` 兜底。每次匹配都按[注册顺序](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/__init__.py)尝试专用规则。注册的具体类决定 `arch_family`，不再按 `model_type` 二次分派。例如只给 `DeepseekV41ForCausalLM` 时也能选中 V4.1。

[attributes.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/attributes.py) 定义供 Layer、IR 和架构实现共用的 `ModelMeta`。[quant.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/quant.py) 负责量化规格与 Scale 口径，[dtypes.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/dtypes.py) 统一精度表和组件覆盖规则。[parser.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/metadata/parser.py) 负责配置解析，保留原 `ModelMeta` 导入路径。DeepSeek 的主干顺序、折叠次数、MTP 和输出头由 [Model](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/deepseek.py) 组织，[Layer](https://github.com/ALLINLLM/llm_simulator/tree/master/src/llmsim/model/layers/deepseek) 只生成对应层。V4/V4.1 的默认调度统一在模型配置解析时确定。

- 结构与现有模型兼容时，先评估是否只需增加路由或架构字段 `extract`。
- 新结构参考 [GenericProfile](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/generic.py) 和 [DeepSeek 实现](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/deepseek.py)，实现 `generic_model_spec` 与 `kv_bytes_per_token`，复用 [Layer 构造器](../layer/README.md)。纯解析模型参考 [BaseArchProfile](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/model/models/base.py)。
- 用极小配置覆盖识别、模型层数、TP 分片、权重总数、每 token KV 字节以及折叠/展开一致性。

```bash
pytest -q tests/test_metadata.py tests/test_registry.py tests/test_profiles_generic.py tests/test_base_profile.py tests/test_deepseek_v3.py tests/test_deepseek_v4.py tests/test_deepseek_v41.py tests/test_glm5.py
```
