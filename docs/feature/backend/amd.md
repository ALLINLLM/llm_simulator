# AMD Instinct GPU：WGP、WMMA 与带宽

[后端目录与跨平台对比](README.md) · [架构推导 HTML](../../devices/amd-nvidia-gpu-architecture-zh.html) · [并行配置](../parallel/README.md)

## 1. 用本地 Qwen 模型建立 AMD 场景

将下列内容保存为仓库根目录的 `amd.yaml`。示例不填写 `hardware.interconnect_bw_gbps`，让模拟器使用设备表中的互联参数。

```yaml
model: examples/models/qwen2.5-7b-instruct
hardware: {backend: mi355x}
framework:
  name: vllm
  quant: bf16
  max_model_len: 8192
  parallel: {tp_size: 2, pp_size: 1}
  batch: {num_requests: 16, max_num_seqs: 32, max_num_batched_tokens: 8192}
infer: {input_tokens: 2048, output_tokens: 256}
```

```bash
llmsim analyze -c amd.yaml -o out/amd/mi355x
llmsim profile -c amd.yaml -o out/amd/mi355x
```

检查 `report.json` 的 `gpu.name` 与 `memory.fits_single`，然后分别查看 Prefill 的矩阵热点、Decode 的访存热点。切换型号时只改 `hardware.backend` 并换输出目录。

## 2. 内置规格

项目单卡稠密峰值单位 TFLOPS，容量 GB，带宽 GB/s。`—` 表示未配置 FP4。

| 键 | 架构 | BF16 | FP8 | FP4 | 容量 | HBM 带宽 | 卡间带宽 |
|---|---|---:|---:|---:|---:|---:|---:|
| `mi300x` | CDNA 3 | 1307.4 | 2614.8 | — | 192 | 5300 | 896 |
| `mi355x` | CDNA 4 | 2516.6 | 5033.2 | 10066.3 | 288 | 8000 | 1075.2 |
| `mi450x` | CDNA 5 | 5000 | 20132.7 | 40265.3 | 288 | 23300 | 3600 |
| `mi455x` | CDNA 5 | 5000 | 20132.7 | 40265.3 | 432 | 23300 | 3600 |

`mi450x` 和 `mi455x` 共用 `mi450_series` 算力模板。在不触发显存容量限制的相同场景中，两者的静态耗时可能一致，不能把容量更大解释为算力更高。MI355X 的 1075.2 按 `7 × 153.6` 计双向互联，不含 PCIe；代入实测带宽时要检查方向和单位。

## 3. 复核 CDNA 5 的计算模型

每条 wave 级矩阵指令的标量等效 MAC 为 `M × N × K`。每个 SIMD 的稳态发射间隔是 `issue_cycles`，不是指令完成延迟。矩阵维度已覆盖整个 wave，**不再乘 Wave32 宽度或额外假定的 Matrix Core 个数**。

```text
每 WGP 每周期 MAC = SIMD/WGP × M × N × K / issue_cycles
稠密 TFLOPS = WGP 数 × 每 WGP 每周期 MAC × 2 × 频率 GHz / 1000
HBM GB/s = 堆栈数 × 每栈接口位宽 × 每引脚有效速率 Gb/s / 8
```

```python
from math import isclose
from llmsim.backends import get_gpu
from llmsim.backends.gpu import calculate_peak_tflops, calculate_hbm_bandwidth_gbps

fp4 = calculate_peak_tflops(256, 4, 2.4, 16, 16, 128, issue_cycles=4)
fp8 = calculate_peak_tflops(256, 4, 2.4, 16, 16, 128, issue_cycles=8)
assert isclose(fp4, 40265.3184) and isclose(fp8, 20132.6592)
assert isclose(get_gpu('mi455x').effective_tflops('fp4'), fp4)
assert calculate_hbm_bandwidth_gbps(8, 1024, 8) == 8192  # 单位示例，不是某型号的实测速率
```

例如 FP4 每 WGP 每周期为 `4 × 16 × 16 × 128 / 4 = 32,768 MAC`。当前发射间隔按公开峰值折算，用作一致性检查，不是独立微基准测得的吞吐。CDNA 3/4 的 CU/MFMA 采用产品表预设，不套用 CDNA 5 的 WGP/WMMA 公式。

## 4. 平台边界

`hardware: {backend: mi355x}` 等选择设备参数，并不安装 ROCm 或选择实际 kernel。vLLM 组合 PCP+DCP 的命令模板识别 `vendor: amd`，生成 `--kv-cache-dtype fp8`，不同于 NVIDIA 模板。是否适用仍需在目标 ROCm、框架、模型和注意力后端组合上确认。通用 FP4 只用于估算。

源码：[AMD 算力模板](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu/amd.py) · [硬件 YAML](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu_backends.yaml)。参考：[AMD Instinct 规格](https://www.amd.com/en/products/specifications/accelerators.html) · [ROCm WMMA 示例](https://rocm.blogs.amd.com/software-tools-optimization/mi450-asm-fp4-gemm-opt/README.html)。
