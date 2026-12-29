# NVIDIA GPU：设备选择与 Tensor Core 峰值

[后端目录与跨平台对比](README.md) · [架构推导 HTML](../../devices/amd-nvidia-gpu-architecture-zh.html) · [Profile](../profile/README.md)

## 1. 运行示例

```bash
llmsim analyze -c examples/analyze_parallel.yaml -o out/nvidia/h200
llmsim profile -c examples/analyze_cp.yaml -o out/nvidia/b300
```

前者是 H200 上的 Qwen TP4 × DP2 与 SP；后者是 B300 上的稀疏 MLA，上下文组为 PCP4、DCP4。**这两条命令用于验证不同功能，不可直接比较两张卡的速度**。单变量对比请使用[统一负载示例](README.md)。

## 2. 内置规格

下表是项目的**单卡稠密**估算参数。计算列单位 TFLOPS，容量 GB，带宽 GB/s。FP4 的 `—` 表示没有该档位。

| 键 | 架构 | BF16 | FP8 | FP4 | 容量 | HBM 带宽 | 卡间带宽 |
|---|---|---:|---:|---:|---:|---:|---:|
| `h20` | Hopper | 148 | 296 | — | 96 | 4000 | 900 |
| `h100` | Hopper，SXM | 989.4 | 1978.9 | — | 80 | 3350 | 900 |
| `h200` | Hopper | 989 | 1978 | — | 141 | 4800 | 900 |
| `b200` | Blackwell | 2250 | 4500 | 9000 | 192 | 8000 | 1800 |
| `b300` | Blackwell Ultra | 2250 | 4500 | 13500 | 288 | 8000 | 1800 |
| `rubin` | Rubin，NVL72 折算 | 4000 | 17500 | 35000 | 288 | 19200 | 3000 |

H100 和 H200 的 BF16 峰值接近。若 workload 受 KV 读取或权重带宽限制，先比较 HBM 流量、带宽和容量，不要从 BF16 峰值直接推导 TPOT。`h20` 未单列向量峰值，默认使用向量代理。

## 3. 复核数值

[计算配置](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu/nvidia.py) 对可明确发射参数的型号使用以下公式。`MAC/core/cycle` 为目标精度下单个 Tensor Core 每周期的标量等效乘加次数，不是指令条数。

```text
TFLOPS = SM 数 × 每 SM 的 Tensor Core 数 × MAC/core/cycle × 2 × 频率 GHz / 1000
```

```python
from math import isclose
from llmsim.backends import get_gpu
from llmsim.backends.gpu import calculate_tensor_core_tflops

peak = calculate_tensor_core_tflops(132, 4, 1.83, mac_per_core_cycle=512)
assert isclose(peak, 989.42976)
assert isclose(get_gpu('h100').effective_tflops('bf16'), peak)
assert get_gpu('rubin').effective_tflops('fp8') == 17500
```

H100 SXM 用 132 个 SM、每 SM 4 个 Tensor Core、1.83 GHz 估算 BF16。B300 的 FP4 用整机 108,000 TFLOPS 除以 8；Rubin 用 NVL72 的单系统稠密值除以 72。**不要再乘 2 作为稀疏加速，也不要把整柜数值当作单卡输入。** H20、H200、B200 则直接从 [YAML](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu_backends.yaml) 读取。

## 4. 部署前核对

- FP8 类型的激活与权重 Scale 按运行时 FP32 计，实际后端若采用打包格式，需要重新核对访存成本。FP4 峰值存在也不表示通用 `--quantization fp4` 可用。
- vLLM 的 PCP+DCP 模板对 NVIDIA 生成 `ag_rs` 和 `fp8_ds_mla`。核对设备、模型、缓存格式与安装版本，尤其是稀疏 MLA 相关依赖。
- 互联为单一带宽参数，不能代替对跨主机路径、拓扑和争用的测量。更换后端前检查场景是否显式覆盖互联。

参考：[H100](https://www.nvidia.com/en-us/data-center/h100/) · [HGX](https://www.nvidia.com/en-us/data-center/hgx/) · [Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)。
