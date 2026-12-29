# Ascend NPU：910B 规格与使用边界

[后端目录](README.md) · [场景校准](../config/README.md) · [部署命令](../search/deploy.md)

当前昇腾入口是 `hardware: {backend: 910b}`。项目复用通用的 `GPUSpec`、`--gpu-yaml` 和报告 `gpu` 字段来描述 NPU，没有独立的 `--npu-yaml`。这里模拟容量、矩阵/向量吞吐、内存与链路开销，**不调用 CANN，也不执行或采集真实 NPU 算子**。

## 1. 先跑现有双卡示例

```bash
llmsim analyze -c examples/analyze_local.yaml -o out/ascend/example
llmsim profile -c examples/analyze_local.yaml -o out/ascend/example
```

[analyze_local.yaml](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_local.yaml) 使用本地 Qwen2.5 配置、SGLang、TP2、PP1，显式指定 `quant: fp8`。这是模拟参数演示，**不能据此推断设备原生 FP8 支持**，也不代表 SGLang 在该环境已验证。用 BF16 作基线时，另存以下场景为 `ascend-bf16.yaml`：

```yaml
model: examples/models/qwen2.5-7b-instruct
hardware: {backend: 910b}
framework:
  name: sglang
  quant: bf16
  max_model_len: 4096
  parallel: {tp_size: 2, pp_size: 1}
  batch: {num_requests: 8, max_num_seqs: 16, max_num_batched_tokens: 4096}
infer: {input_tokens: 1024, output_tokens: 256}
```

```bash
llmsim analyze -c ascend-bf16.yaml -o out/ascend/bf16
llmsim profile -c ascend-bf16.yaml -o out/ascend/bf16
```

示例之间的负载、CPU、容量和精度均可能不同，不应直接按两份报告的延迟计算量化加速比。要比较精度，请复制同一份基线后只改 `quant`。

## 2. 设备表与报表的对应关系

| 项目 | 内置 910B 取值 | 解释 |
|---|---:|---|
| BF16 / FP16 | 376 / 376 TFLOPS | 当前矩阵计算峰值参数，不是某个具体 kernel 的可达值 |
| FP8 / INT8 倍率 | 2 / 2 | 通用倍率假设；`list-backends` 中 FP8 的 752 来自 `376 × 2`，不是原生指令或兼容性证明 |
| FP4 | 未配置 | 不应用通用 FP4 场景估算该设备 |
| 单卡容量 | 64 GB | 对照 `memory.total_gb`，还需预留系统开销 |
| 本地内存带宽 | 1600 GB/s | 影响权重、KV、激活的访存成本 |
| 卡间互联 | 392 GB/s | 单一带宽代理；实际跨节点拓扑需独立校准 |
| 向量峰值 | 23.5 TFLOPS 等效 | 未单列 `tflops_vector` 时按 `376 / 16` 回退，不是硬件测量 |

Profile 中 `Matrix Core` 可理解为矩阵计算路径，`Vector Core` 为向量计算路径，`Communication` 为通信。它们是跨平台统一的分类，并非 Ascend 的物理单元数量、执行时序或实际 Cube / Vector 指令利用率。`HBM 字节` 是估算读写量，不是 profiler 采集值。

## 3. 适配本地环境

1. 确认实际 SKU、可用显存、精度与设备间连接，先用可信的 BF16/FP16 工作负载对齐。检查 `report.json` 的 `gpu.name`、`framework.quant`、`memory.fits_single` 和 `warnings`。
2. 复制[硬件目录](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu_backends.yaml) 的 `910b` 条目，保持顶层 `backends`。直接填写实测或已确认的参数；当前 `peak_profile` 只内置 AMD / NVIDIA 模板，不要指定不存在的 Ascend 模板。
3. 用 `--gpu-yaml` 指定该表，以 `hardware.calib_yaml` 调整矩阵、内存和互联效率。若录入的已是有效带宽，注意不要再重复施加相同折扣。
4. `gen-deploy` 只产生通用引擎模板，不处理 CANN、设备可见性、厂商插件、HCCL、跨机网络或特定权重格式。部署前在目标环境逐项确认，不能把 `search` 的可行配置当成兼容性清单。

实现：[统一设备规格](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/spec.py) · [算子计时](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/sim/timing.py) · [加载器](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/catalog.py)。
