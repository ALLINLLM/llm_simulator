# Profile：从 Excel 热点回查算子成本

[功能索引](../README.md) · [算子接口](../operator/README.md) · [并行与关键路径](../parallel/README.md) · [校准](../config/README.md)

`profile` 根据静态计算图生成三张工作表：`算子明细`、`热点分析` 和 `统计汇总`。前两张是正式 Excel Table，可以直接筛选、聚合和使用结构化引用；统计汇总保存 E2E、校准参数和统计口径。它不启动推理服务，不采集 GPU 或 NPU 硬件计数器。数据在导出时已算好，手工改表不会触发重新模拟。

`profile` 是计时结果的消费者。逐算子 Roofline、阶段汇总和 PP 关键路径由 [sim/timing.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/timing.py) 计算；[硬件后端](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/hardware.py) 提供互联带宽和设备标定，[模拟层](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/calibration.py) 应用算力利用率、PP 折扣和投机加速。调整时延假设时先区分 `hardware.calib_yaml` 与顶层 `calib_yaml`，见[教学卡实验](../../training/labs.md)。工作量错误要回查模型，列名、分组或排版问题才修改报表。

## 1. 生成与定位

```bash
llmsim profile -c examples/search.yaml -o out/profile/base
llmsim profile -c examples/analyze_cp.yaml -o out/profile/cp
llmsim profile -c examples/analyze_deepseek_v3_ep.yaml -o out/profile/ep --expand
```

1. 打开 `out/profile/base/profile.xlsx` 的「统计汇总」，查看 TTFT、TPOT、显存警告、并行卡数和校准口径。
2. 在「热点分析」中按 `阶段` 分别筛选 Prefill 和 Decode，查看 `排名`、`阶段占比 %`、`累计占比 %`、`主要瓶颈`。两个阶段各自归一，不能跨阶段相加。
3. 用 `明细行号` 回到「算子明细」的原始行，检查 `最慢实例`、输入 Shape、调用次数和 `PP Stage`。行号是导出时的静态编号，排序明细后不再可靠。
4. 比较优化前后的绝对毫秒和阶段总时间。占比上升有可能只是其他算子变快了。

## 2. 用 Excel Table 聚合

`算子明细`、`热点分析` 和 `统计汇总` 都按正式 Excel Table 导出，表名分别为 `OperatorDetails`、`HotspotAnalysis` 和 `ProfileSummary`。数值字段使用真正的数值单元格，不是数字字符串；工作簿设置为打开时自动重算。

可以直接使用结构化引用：

```excel
=SUM(OperatorDetails[FLOPs])
=SUM(OperatorDetails[HBM 字节])
=SUM(OperatorDetails[通信字节])
=SUBTOTAL(9,OperatorDetails[算子耗时 ms])
=SUM(HotspotAnalysis[总耗时 ms])
```

如果使用普通 A1 范围，范围只应包含数据行，例如：

```excel
=SUM(AM2:AM174)   # FLOPs
=SUM(AN2:AN174)   # HBM 字节
```

E2E、校准系数和统计口径不再混入算子明细尾部，而是放在「统计汇总」表中。这样筛选、`SUM`、`SUBTOTAL`、透视表和 Power Query 不会把说明文字当作数据区的一部分。

## 3. 算子明细：容易混淆的列

| 列 | 读法 |
|---|---|
| `总请求数` / `有效总并发` / `批量` | 阶段全局请求数 / 容量与预算限制下同时推进的请求数 / 当前副本的本地批量。 |
| `本块全局序长` / `本地序长` / `KV 长度` | 未补齐的全局查询宽度 / 普通 TP FFN 的每请求行数 / 该步上下文预算。单个 SP 或注意力算子的真实布局还要看 Shape。 |
| `TP` / `Attention TP` / `Attention 计算头切分度` | 模型 TP / 非复制注意力投影组宽 / 本阶段计算头切分度。`每卡查询序长` 表示每请求在本 rank 上的 Q 行数。 |
| `输入张量` / `输入 Shape` / `输入 dtype` | 三列按分号分隔且同序对应。输出列同理。Shape 是一次调用的视图，不乘调用次数。 |
| `SP` / `算子 SP` / `CP 模式` | SP 配置上限 / 模型阶段图确定的实际 SP 组宽 / 当前阶段的主要上下文切分模式。Profile 不生成或替换 SP 算子。 |
| `计费精度` / `峰值 TFLOPS` | 选择估算计算时间的硬件峰值档位，不是所有张量的存储类型或实际累加器精度。通信路径无算力档位。 |
| `调用次数` / `单次耗时 ms` / `算子耗时 ms` | 折叠层数及同形块重复已计入总耗时、FLOPs、HBM 与链路字节。不要将总量再乘调用次数。 |
| `HBM 字节` / `通信字节` | 本端内存读写量 / 对外链路流量。CP 通信算子只估链路，不额外收取打包内核的 HBM。 |
| `有效专家对` / `分配专家对` / `命中专家数` | 单次调用的计算任务量 / 缓冲区行数 / 去重专家数期望。`专家命中率 %` 是命中专家数除以常驻槽位，不是 L2 命中率。 |
| `专家权重读取字节` | [MoE 专家 GEMM](../model/moe.md) 的 B 及权重 Scale，已乘调用次数，包含在 `HBM 字节` 内。 |
| `Stage 内占比 %` / `阶段占比 %` | 本段本地时间占比 / 本阶段去重串行设备工作量占比。后者不是流水线墙钟时间的占比。 |

**例：FP8 GEMM**。`x_quant; x_scale; weight_quant; weight_scale` 对应 `fp8; fp32; fp8; fp32`，输出可为 `bf16`，计费精度仍为 `fp8`。矩阵按主运算选档；`FP32 等效` 是向量成本代理。缺少向量峰值时使用 BF16 矩阵峰值的 1/16 并在备注说明。详见[量化规则](../model/memory-quantization.md)。

**例：Decode 的 Q 头数为什么变多？** 在 [DeepSeek V3 TP8 示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v3_ep.yaml) 的 `framework.parallel` 中增加 `dcp_size: 4`。总 Q 头数为 128 时，投影仍按 TP8 切分，每卡 16 头。MLA 吸收后的 Q 每头宽 576，因此 `dcp_q_gather` 的输入末维为 `16 × 576 = 9216`，输出为 `64 × 576 = 36864`，与 `attn_mla` 输入一致。此处 `dcp_tp_group_size=4` 是收集组宽，`decode_head_parallel_size=2` 才是 Attention 计算时的头切分度。`dcp_output_scatter` 将结果恢复为每卡 16 头。不要将这一扩头倍数用于普通 FFN 或显存中的 KV 头数。

**例：SGLang TP4、PCP2**。在 [DeepSeek V3.2 示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_cp.yaml) 中将 `framework.name` 改为 `sglang`，将整个 `framework.parallel` 替换为 `{tp_size: 4, pcp_size: 2}`。Prefill 的 `本地序长` 为 2048，`每卡查询序长` 为 1024。检查 `mla_q_b`、`mla_o_proj` 的输入均为 1024 行，O 的归约组宽为 2；`pcp_ffn_gather` 后的 `gateup_proj` 为 2048 行。Decode 仍用 Attention TP2 的权重，每请求只投影 1 行。详见[投影权重及通信规则](../parallel/README.md)。

**跨阶段核对**：Prefill（含稀疏 Attention）用 `attention_tp_size`，Decode 用 `decode_head_parallel_size`。以 TP8、DCP4 为例，Prefill 是 16 头而不是 64 头，即便尾块只有一个 token 也不会切换为 Decode。需要跨卡通信时，模型直接生成相应的 Gather 或输出归约；纯布局视图不计通信。可用[阶段图示例](../layer/graph.md)核对 `num_heads` 与形状。

## 4. 时间、效率与热点

以一次调用为单位，F 为 FLOPs、H 为 HBM 字节、W 为链路字节，峰值 P 用 TFLOPS，带宽用 GB/s。下式结果均为毫秒：

```text
计算 = F / (P × 计算校准系数 × 10^9)
访存 = H / (HBM带宽 × HBM校准系数 × 10^6)
通信 = 启动延迟μs / 1000 + W / (链路带宽 × 链路校准系数 × 10^6)  # W > 0 时
单次耗时 = max(计算, 访存, 通信)
```

除上式外，`attention_coef` 只缩放 Attention 和索引打分的计算时间，`parallel.gather_coef` 只缩放 CP 传输的带宽时间项。FLOPs、HBM 和链路字节均保留模型原值，启动次数不变。`compute.comm_time_s` 汇总一次首批 Prefill 与一次稳态 Decode 的链路服务时间，包含 TP/SP/EP/CP/PP，对配对的接收端去重，不等于 PP 重叠后的关键路径时间。解析模型只计已有的解析通信项，不能视为完整算子统计。

计算、访存、通信利用率用完成量除以「理论峰值 × 算子耗时」，不是直接把校准系数填入单元格。例如计算利用率是 `F / (P × 单次耗时ms × 10^9)`。算术强度为 `F/H`；空白表示不适用、无工作量或未建模。低计算利用率不一定意味着应该换更高算力的卡，先比较哪个时间最大。

热点按阶段、算子类型、Kernel、执行路径和计费精度聚合。耗时按去重后的行累加；利用率按时间加权，明细引用选该组累计耗时最大的行。融合内核只按主路径归类。排查计算瓶颈看矩阵形状与精度，访存瓶颈看权重、KV 读取和复用，通信瓶颈看组宽、消息字节数与启动次数。

## 5. 验证 PP 和端到端时间

- 成对的 Send/Receive 都有本地耗时。若两端各耗时 0.1 ms，两段本地各记 0.1 ms，端到端只增加 0.1 ms。跨段汇总应看 `去重耗时 ms`、`去重通信字节`。未配对的接收不会清零。
- `串行设备 ms − PP 重叠节省 ms` 是流水线设备关键路径。表尾 TTFT 按关键路径拆分，不是将所有 Stage 本地时间相加。单段或单块通常没有重叠节省。
- Decode 按 `max(设备步时, CPU调度步时) / 投机加速比` 估算 TPOT。表尾各项已按加速比折算，CPU 只列额外等待。不要再除本地批量。

## 6. Python 回读示例

安装 `dev` 依赖并执行第一节命令后，按列名读取每阶段第一名，避免依赖固定的 Excel 列号：

```python
from openpyxl import load_workbook

book = load_workbook('out/profile/base/profile.xlsx', read_only=True, data_only=True)
try:
    rows = book['热点分析'].values
    header = next(rows)
    for values in rows:
        row = dict(zip(header, values))
        if row.get('排名') == 1:
            print(row['阶段'], row['算子类型'], f"{row['阶段占比 %']:.1%}", row['明细行号'])
finally:
    book.close()
```

实现：[成本模型](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/timing.py) · [汇总和热点](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/profile/report.py) · [Excel 写入](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/profile/xlsx.py)。验证：`pytest -q tests/test_profile.py tests/test_pipeline.py`。
