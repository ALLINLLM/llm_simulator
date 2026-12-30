# 场景配置与校准

[功能索引](../README.md) · [设备标定](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/calibration.yaml) · [策略校准](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/calibration.yaml) · [配置解析代码](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/config.py)

一个场景由模型、硬件、框架、请求负载组成。建议从 [search.yaml](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml) 复制后修改，先运行 `analyze`，再用 `profile` 验证实际批量和各步的形状。

## 1. 完整的分析场景

保存为 `workload.yaml`，从项目根目录运行 `llmsim analyze -c workload.yaml -o out/workload`。这是分析配置；`search` 另需给定两项[延迟上限](../search/README.md)。

```yaml
model: examples/models/qwen2.5-7b-instruct
hardware:
  backend: h200
  topology: nvlink
  interconnect_bw_gbps: 900
  cpu: {num_sched_cores: 8, sched_cost_us_per_step: 50, us_per_token_cpu: 1}
framework:
  name: vllm
  max_model_len: 8192
  parallel: {tp_size: 2, pp_size: 2, dp_size: 1, enable_sp: false}
  batch: {num_requests: 16, max_num_seqs: 64, max_num_batched_tokens: 8192}
  chunked_prefill: {enabled: true, chunk_size_tokens: 1024, pp_overlap: true}
  prefix_caching: {enabled: true, prefix_hit_ratio: 0.25}
  spec_decode: {enabled: false, num_spec_tokens: 3, draft_hit_rate: 0.8}
  sampling: {system_tokens: 0, reasoning_tokens: 0, beam_width: 1}
infer:
  input_tokens: 4096
  output_tokens: 256
  prefill: {num_requests: 8}
  decode: {num_requests: 48, input_tokens: 2048}
```

### Prefill / Decode 独立并行

当两个阶段需要不同的 TP、PP、DP、EP、PCP、DCP 或 SP 配置时，在公共 `parallel` 下分别写阶段覆盖：

```yaml
framework:
  parallel:
    tp_size: 4
    pp_size: 1
    prefill:
      tp_size: 8
      pcp_size: 2
    decode:
      tp_size: 2
      dp_size: 4
      dcp_size: 2
```

Worker 会在构建阶段分别切分权重并物化两套模型。阶段覆盖只替换显式字段，其余字段继承公共配置；`FrameworkConfig.parallel` 默认表示 Prefill，代码中按阶段读取时使用 `parallel_for(prefill=True/False)`。

### 字段优先级与单位

| 字段 | 缺省或约束 | 用法 |
|---|---|---|
| `model` / `hardware.backend` | 模型必填；后端默认 `h200` | 本地路径相对运行目录；硬件键见 [平台目录](../backend/README.md)。 |
| `framework.name` / `quant` | `vllm` 或 `sglang`；未指定精度时 worker 采用模型量化方法 | `quant` 是估算假设，不会转换模型。 |
| `framework.parallel` | 各组默认 1，SP 默认关闭 | 只在此块写并行字段。可在其中增加 `prefill` / `decode` 子块覆盖阶段配置；未覆盖字段继承公共值。`framework.tp_size` 等外层写法直接报错。 |
| `framework.batch` | `num_requests=100`、`max_num_seqs=64`、`max_num_batched_tokens=8192` | 请求数为全局并发；后两项分别限制每副本序列数和一批的 token 预算。 |
| `infer` | `input_tokens=512`、`output_tokens=256` | 两阶段的 `num_requests`、`input_tokens` 可独立覆盖。输出长度看 `infer.output_tokens`，不要用 `sampling.max_new_tokens` 替代。 |
| `framework.max_model_len` | `analyze` 省略时用模型位置上限 | 搜索未指定时按场景需求设置。预留输入、系统提示和生成长度所需空间。 |
| `hardware` | `interconnect_bw_gbps=0` 回退设备表 | 正数以 GB/s 覆盖卡间带宽。`topology` 可为 `single`、`nvlink`、`ib`、`multi-node`，标签本身不会生成多级链路仿真。 |
| `hardware.gpu_yaml` | 设备目录，必须有非空 `backends` | `--gpu-yaml` 优先。自定义目录完整替换内置目录，并非只改一张卡。 |
| `hardware.cpu` | 8 核，固定 50 μs/步，1 μs/条 | `--cpu-yaml` 文件替代整个 CPU 块，直接写三个字段，不再嵌套 `cpu:`。未写字段取内置值。 |
| `hardware.calib_yaml` / `calib_yaml` | 设备标定 / 框架与估算策略 | 可分别指定，按字段覆盖各自的默认值。所有文件路径相对当前工作目录。 |

### 迁移已有场景

顶层只接受 `model`、`hardware`、`framework`、`infer`、`calib_yaml`、`search`。把原顶层 `backend`、`gpu_yaml`、`cpu` 移入同一个 `hardware` 块，不要再写第二个同名 YAML 块。旧位置会报错，避免设备选择被忽略。设备目录文件自身仍用复数 `backends`，不要放到场景中。

旧 `cp_size` / `cp_mode` 按阶段改为 `pcp_size` 或 `dcp_size`。用 `enable_sp: true` 开启序列并行，`sp_size` 是派生值，不再作为输入。Python 构造 `FrameworkConfig` 时直接使用 `tp_size`、`pcp_size`、`dcp_size` 等关键字。

旧混合校准文件不能直接使用。把 `utilization.default` 和 `utilization.per_backend` 移到硬件文件的 `compute_utilization` 与 `per_backend`，把 `profile` 下三项移到硬件文件顶层。`utilization.per_framework` 改为策略文件的 `framework_utilization`。移除不用的 `tp.comm_coef` 和 `dtype_bytes`；通信由算子计量，字节表由模型元数据维护。参见[完整的四文件示例](../../training/lab/scene.yaml)。

### 检查 Decode 的逻辑 Head 并行度

只需配置 `tp_size`、`pcp_size` 和 `dcp_size`。`dcp_tp_group_size` 和 `decode_head_parallel_size` 是 `ParallelConfig` 只读派生属性，不能作为独立并行开关。以下示例以兼容的 128 头 MLA 模型为例：

```python
from llmsim.model.structure import ParallelConfig

par = ParallelConfig(framework='vllm', tp_size=8, dcp_size=4)
assert par.world_size == 8
assert par.dcp_tp_group_size == 4       # 组内覆盖 4 个 TP 位置
assert par.decode_head_parallel_size == 2
assert 128 // par.attention_tp_size == 16  # Q 投影头数
assert par.attention_heads_for(128, prefill=True) == 16   # Prefill：128 / Attention TP
assert par.attention_heads_for(128, prefill=False) == 64  # Decode：128 / HP

sg = ParallelConfig(framework='sglang', tp_size=4, pcp_size=2)
assert sg.attention_tp_size == 2 and sg.local_query_length(17) == 9
assert 128 // sg.attention_tp_size == 64  # 每卡投影 64 头，非 32 头
```

该片段只验证拓扑。模型的 KV 头、副本和 PCP 组合约束仍由 `validate_parallel(meta, par)` 检查，详见[并行组与头切分](../parallel/README.md)。

## 2. 哪些开关会改变时间？

- **分块**：`chunked_prefill` 默认开启，每请求块宽上限 2048，不能突破 `max_num_batched_tokens`。`pp_overlap` 默认 `true`，多段 PP 和多块才有重叠收益。关闭分块也不会取消整批的 token 预算。
- **前缀缓存**：设完整前缀为 `L = Prefill 输入 + system_tokens + reasoning_tokens`。开启时有效计算长度近似 `max(1, int(L × (1 − prefix_hit_ratio × save_ratio)))`。命中部分仍属于可见历史，不要同步从 KV 中去掉。示例中 `save_ratio=0.9`，4096 个输入 token 约需重算 3174 个。
- **Decode**：平均上下文为 `Decode 输入 + system_tokens + floor(output_tokens/2)`，再按 DCP 分片。`reasoning_tokens` 当前作为额外 Prefill 负载，并未模拟完整思维链采样。`beam_width` 影响 KV 预留。温度、Top-P、调度策略等配置不等于精确的逐请求事件仿真。
- **投机解码**：默认关闭。开启时加速比为 `max(1, min(max_speedup, num_spec_tokens × draft_hit_rate))`，作用在稳态步时上。没有单独跑 draft 模型。建议将命中率、前缀命中比例均设置在 0–1。
- **CPU 调度**：图模型批次的 CPU 时间约为 `(sched_cost_us_per_step + Decode批量 × us_per_token_cpu) / 1000` ms。仅超出设备时间的部分显示为 CPU 等待；`num_sched_cores` 不会自动线性缩短该时间。

## 3. 用实测结果校准

[硬件标定](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/calibration.yaml) 和 [策略校准](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/calibration.yaml) 独立加载，互不替换。两者均可只写改动项；例如只写 `fragmentation.kv_frag_ratio` 不会清空同组的激活系数。硬件配置由 [HardwareConfig](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/hardware.py) 解析，策略文件由 [config/calibration.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/calibration.py) 解析。完整实验见[降低有效 HBM 带宽](../../training/labs.md)。

以下命令演示用[CPU 文件](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/cpu_scheduler.yaml)覆盖场景：

```bash
llmsim analyze -c examples/analyze_parallel.yaml --cpu-yaml src/llmsim/backends/cpu_scheduler.yaml -o out/config/cpu
```

| 区域 | 参数及影响 |
|---|---|
| 计算 | 硬件 `per_backend` → 策略 `framework_utilization` → 硬件 `compute_utilization`（0.60）。后端键使用设备显示名，如 `NVIDIA H200`；PP>1 时再乘 `pp.util_penalty`。 |
| 访存与通信 | 硬件 `hbm_utilization`、`link_utilization` 取 `(0,1]`；`link_latency_us` 为单次启动微秒数。`parallel.gather_coef` 只调 CP 带宽时间项，`attention_coef` 只调注意力与索引计算时间，不改变原始字节和 FLOPs。 |
| 显存 | `fragmentation.kv_frag_ratio`、`act_overhead_ratio`、`sp_activation_fraction` 分别控制 KV 碎片、激活系数和 SP 可切比例。 |
| 缓存与投机 | `prefix_caching.save_ratio`、`spec_decode.max_speedup`。`decode_weights_bounded` 是模型级估算的权重带宽下界开关，图模型主计时看各算子的 Roofline。 |

校准顺序：先固定模型精度、并行度、ISL/OSL、Batch 和硬件；用单卡算例区分算力与 HBM 限制，再用多卡测试拟合链路启动和带宽，最后校验完整 TTFT/TPOT。每次只改一类系数，用另一组负载验证。不要通过提高计算利用率来抵消错误的卡数、KV 长度或排队时间。

检查入口：[配置测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_sim_config.py) · [性能测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_compute.py) · [流水线与独立负载测试](https://github.com/ALLINLLM/llm_simulator/blob/master/tests/test_pipeline.py)。
