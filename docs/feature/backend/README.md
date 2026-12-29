# 硬件后端：选择设备、对比平台与自定义规格

[功能索引](../README.md) · [NVIDIA GPU](nvidia.md) · [AMD GPU](amd.md) · [Ascend NPU](ascend.md)

这里的「后端」是**设备规格和成本模型**。`hardware.backend` 选择硬件，`framework.name` 选择 vLLM 或 SGLang 的模拟规则。改硬件键不会加载 CUDA、ROCm 或 CANN，不会探测本机设备，也不保证命令能在目标环境执行。

## 1. 查看可选型号

```bash
llmsim list-backends
```

| 平台 | `hardware.backend` 键 | 专题 |
|---|---|---|
| NVIDIA GPU | `h20`、`h100`、`h200`、`b200`、`b300`、`rubin` | [Tensor Core、单卡与整机折算](nvidia.md) |
| AMD Instinct GPU | `mi300x`、`mi355x`、`mi450x`、`mi455x` | [WGP、SIMD、WMMA 与 HBM](amd.md) |
| 华为昇腾 NPU | `910b` | [通用算力映射、精度假设与适用边界](ascend.md) |

以[内置硬件表](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu_backends.yaml)和 `list-backends` 实际输出为准。`-` 表示该精度没有配置峰值。数字是单设备、稠密口径的模拟输入，不等于厂商稀疏峰值或应用实测吞吐。

## 2. 固定负载比较三种平台

以下片段读取 [search.yaml](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/search.yaml) 的基础配置，统一 BF16、TP2、PP2 和输入负载，只改变后端。去掉场景中的带宽覆盖，使用各自设备表。脚本会创建 `out/devices` 下的三个场景与独立报告目录，不会修改源示例。

```python
import json
from pathlib import Path
import subprocess
import yaml

base = yaml.safe_load(Path('examples/search.yaml').read_text())
base.pop('search', None)
base['framework']['quant'] = 'bf16'
root = Path('out/devices')
root.mkdir(parents=True, exist_ok=True)
for backend in ('h200', 'mi355x', '910b'):
    path = root / f'{backend}.yaml'
    path.write_text(yaml.safe_dump(dict(base, hardware={'backend': backend}), sort_keys=False))
    subprocess.run(['llmsim', 'analyze', '-c', str(path), '-o', str(root/backend)],
                   check=True, stdout=subprocess.DEVNULL)
    r = json.loads((root / backend / 'report.json').read_text())
    c = r['compute']
    print(backend, r['memory']['fits_single'], round(1000*c['ttft_s'], 2),
          round(c['tpot_ms'], 3), round(c['throughput_tps'], 1))
```

输出依次为设备、显存是否可容纳、TTFT ms、TPOT ms 和 Decode TPS。先排除超容项，再看热点。实际比较还要统一带宽方向、精度支持、模型版本和软件栈，并分别校准。不要把这个静态对比当作跨厂商跑分。

## 3. 添加自定义硬件

把下面的**假设参数**保存为 `device-catalog.yaml`。在 `backends` 下使用小写键；场景中的 `hardware.backend` 必须能在这张表中找到。新文件的 `backends` 会整体替换内置条目，不是对单个型号做深度合并。

```yaml
backends:
  lab_card:
    name: Lab Card
    tflops_bf16: 500
    tflops_fp16: 500
    tflops_fp8_mult: 2
    tflops_int8_mult: 2
    tflops_vector: 30
    mem_bw_gbps: 3200
    vram_per_card_gb: 128
    interconnect_bw_gbps: 600
```

```bash
llmsim list-backends --gpu-yaml device-catalog.yaml
```

复制一份已有场景为 `lab.yaml`，将 `hardware.backend` 改为 `lab_card`，运行 `llmsim analyze -c lab.yaml --gpu-yaml device-catalog.yaml -o out/lab`。也可把 `gpu_yaml: device-catalog.yaml` 放在 `hardware` 块内。若沿用公式模板，需同时提供 `vendor` 和已注册的 `peak_profile`；同一条目的显式 YAML 字段优先。没有模板的设备直接填数值。

| 字段 | 计量与回退规则 |
|---|---|
| `tflops_bf16` / `tflops_fp16` | 单卡矩阵峰值，TFLOPS。BF16 必须为正；未给有效 FP16 峰值时回退 BF16。 |
| `tflops_fp8_mult` / `tflops_int8_mult` | 相对 BF16 的倍率，当前默认 2。INT4 也使用 INT8 倍率代理。模型倍率并非硬件支持声明。 |
| `tflops_fp4` | FP4 的绝对峰值，不使用 INT4 倍率。不支持时省略，不要填 0。 |
| `tflops_vector` | FP32 等效向量峰值，留空时 Profile 使用 BF16 峰值的 1/16 代理。 |
| `mem_bw_gbps` / `interconnect_bw_gbps` | 分别为本地内存和卡间互联带宽，均为十进制 GB/s。不要填 Gb/s 或跨池 KV 带宽。 |
| `vram_per_card_gb` | 单卡可用容量，单位 GB。希望留出系统占用时可按可用容量而非铭牌总量录入。 |

`hardware.interconnect_bw_gbps` 为正数时会覆盖该设备的卡间带宽。`search.kv_bandwidth_gbps` 是独立参数，控制分离部署的跨池交接。`hardware.calib_yaml` 所指文件的 `per_backend` 按显示名（如 `Lab Card`）匹配，见[校准指南](../config/README.md)。

## 4. 硬件配置与策略的边界

- [hardware.py](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/hardware.py) 解析场景 `hardware` 块，生成 `HardwareConfig`；`link_bandwidth(gpu)` 给计时和搜索提供相同的带宽。`topology` 仅记录标签，不推导交换机或网络跳数。
- [设备校准](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/calibration.yaml) 维护算力利用率、HBM、链路效率与启动延迟。[CPU 文件](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/cpu_scheduler.yaml) 维护调度默认值。`--cpu-yaml` 传入的文件替代场景 `hardware.cpu`，缺项从默认值补齐。
- [策略校准](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/config/calibration.yaml) 不包含设备表。使用 [教学卡实验](../../training/labs.md) 可以对照相同算子图、不同有效带宽的时延变化。
- 复核时看 `report.json.gpu` 的设备规格及 `compute.hardware` 中的配置快照。有图时 `model.json.hardware` 也保存同一份设置。

实现：[目录加载](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/catalog.py) · [精度回退](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/spec.py) · [峰值公式](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/gpu/__init__.py)。

```bash
pytest -q tests/test_backends.py tests/test_gpu_peaks.py
```
