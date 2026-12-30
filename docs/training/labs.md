# 第二讲：读报告、改变量、定位瓶颈

[课程首页与安装](README.md) · [上一讲：原理](principles.md) · [下一讲：方案答辩](deployment.md)

先按首页生成 `$OUT/base`。下列命令使用同一个 Bash 终端；每组实验另写目录，不修改仓库原始示例。每次先预测结果，再查一个能支持或推翻预测的字段。

## 实验 1：为什么 Excel 中的算子时间之和比 TTFT 大？

打开 `base/profile.xlsx` 的「热点分析」，按阶段分别看排名第一的算子。通过「明细行号」跳回「算子明细」，查看调用次数和三条耗时路径。

| 阶段 | 热点 | 调用次数 | 汇总耗时 | 判断依据 |
|---|---|---:|---:|---|
| Prefill | `gateup_proj` | 112 | 233.29 ms | 28 层 × 4 个块；计算路径最长 |
| Decode | `attn` | 28 | 1.5164 ms | 一个稳态步访问长历史，访存路径最长 |

调用次数已经计入汇总耗时。PP2 让第一个段处理下一块时，第二个段可以处理前一块。两个段各自花掉的时间都在明细里，但它们有一部分同时发生。

**关掉流水线重叠，其他条件不变：**

```bash
python - "$OUT" <<'PY'
from pathlib import Path
import sys, yaml
cfg = yaml.safe_load(Path('examples/search.yaml').read_text())
cfg['framework']['chunked_prefill']['pp_overlap'] = False
(Path(sys.argv[1]) / 'serial.yaml').write_text(yaml.safe_dump(cfg))
PY
llmsim analyze -c "$OUT/serial.yaml" -o "$OUT/serial"
python - "$OUT" <<'PY'
from pathlib import Path
import json, sys
for case in ('base', 'serial'):
    c = json.loads((Path(sys.argv[1]) / case / 'report.json').read_text())['compute']
    print(case, '首批 FLOPs', c['prefill_batch_flops'], '串行 ms', round(c['prefill_serial_ms'], 3),
          '重叠 ms', round(c['pp_overlap_ms'], 3), 'TTFT ms', round(c['ttft_s'] * 1000, 3))
PY
```

对照答案：两次首批均为 `230,750,254,481,408 FLOPs`。打开重叠时 `479.403 − 177.434 ≈ 301.968 ms`（显示值有舍入），关闭时 TTFT 约 479.403 ms。变化的是调度，不是模型少做了 37% 的运算。也不能把串行时间直接除以 PP 段数。

## 实验 2：只降低有效显存带宽，会先影响哪个阶段？

[教学场景](lab/scene.yaml)与课程基线采用相同模型、负载、并行和精度。虚拟设备 `lab` 复制了基线使用的峰值；唯一改变计时的假设是 HBM 利用率从 0.80 降到 0.40。设备名和拓扑标签不带来额外加速。

```bash
llmsim list-backends --gpu-yaml docs/training/lab/devices.yaml
llmsim analyze -c docs/training/lab/scene.yaml -o "$OUT/lab"
llmsim profile -c docs/training/lab/scene.yaml -o "$OUT/lab"
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
def read(case, file):
    return json.loads((root / case / file).read_text())
assert read('base', 'graph.json') == read('lab', 'graph.json')
for case in ('base', 'lab'):
    r = read(case, 'report.json')
    c = r['compute']
    print(r['gpu']['name'], c['hardware']['calibration']['hbm_utilization'],
          round(r['memory']['total_gb'], 4), round(c['ttft_s']*1000, 3), round(c['tpot_ms'], 4))
PY
```

| 场景 | 有效 HBM | 每卡容量 | TTFT | TPOT | Decode Attention |
|---|---:|---:|---:|---:|---:|
| 基线 | 3840 GB/s | 11.7153 GB | 301.968 ms | 3.5971 ms | 1.5164 ms |
| 教学卡 | 1920 GB/s | 11.7153 GB | 318.464 ms | 7.0357 ms | 3.0328 ms |

Decode 的 Attention 时间翻倍，但整个 Decode 步并没有精确翻倍，因为还有不受 HBM 限制的工作。Prefill 的主要热点是矩阵计算，变化较小。两份首块图相同，说明硬件参数没有改写算子工作量。

**如何换成自己的设备？** 复制下列文件到实验目录，并把场景中引用的路径一起改掉。不要把课堂假设当作厂商规格。

| 文件 | 场景入口 | 要改什么 |
|---|---|---|
| [设备目录](lab/devices.yaml) | `hardware.gpu_yaml` | 在 `backends` 下定义小写键，用 `hardware.backend` 选择；写单卡稠密 TFLOPS、GB、GB/s。自定义目录整张替换，不追加。 |
| [设备标定](lab/hardware.yaml) | `hardware.calib_yaml` | 计算、HBM、链路利用率及启动延迟。`per_backend` 匹配显示名 `Lab Card`，不是键 `lab`。 |
| [场景策略](lab/policy.yaml) | 顶层 `calib_yaml` | 框架利用率、PP 折扣、缓存与碎片等。两份校准都可只写改动项。 |
| [CPU 参数](https://github.com/ALLINLLM/llm_simulator/blob/master/src/llmsim/backends/cpu_scheduler.yaml) | `hardware.cpu` 或 `--cpu-yaml` | 文件中直接写调度字段。命令行文件替代整个场景 CPU 块，省略的字段取内置值。 |

算力利用率按设备显示名、框架名、通用值依次选第一个命中项，多段 PP 再乘段内折扣。带宽字段虽以 `gbps` 结尾，输入单位是 **GB/s**；若资料写 400 Gb/s，需先除以 8，理论上限 50 GB/s，实际有效值还需测量。

## 实验 3：权重不足 100 GB，为什么 141 GB 的卡放不下？

```bash
llmsim analyze -c examples/analyze_deepseek_v3_ep.yaml -o "$OUT/long"
python - "$OUT" <<'PY'
import sys, yaml
from pathlib import Path
cfg = yaml.safe_load(Path('examples/analyze_deepseek_v3_ep.yaml').read_text())
cfg['framework']['max_model_len'] = 8192
(Path(sys.argv[1]) / 'short.yaml').write_text(yaml.safe_dump(cfg))
PY
llmsim analyze -c "$OUT/short.yaml" -o "$OUT/short"
```

[DeepSeek V3 TP8、EP8](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v3_ep.yaml) 的单卡权重约 98.99 GB。默认按模型位置上限 163,840 和 64 条序列预留，KV 就有 368.43 GB，总量约 485.97 GB，`memory.fits_single=false`。报告仍能输出 TTFT，不能据此部署。

如果服务合同允许把**最大上下文**改为 8192，KV 降到 18.42 GB，每卡总量约 118.46 GB。当前请求仍是 2048 输入、512 输出，计时不变。这个实验改变了允许服务的范围，不是免费优化。若确实要支持原长度，应重新评估并发、分片、设备容量及实机余量。

## 实验 4：并行开关是否真正生效？

```bash
llmsim analyze -c examples/analyze_parallel.yaml -o "$OUT/sp"
llmsim infershape -c examples/analyze_parallel.yaml --expand -o "$OUT/expanded"
llmsim analyze -c examples/analyze_cp.yaml -o "$OUT/cp"
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
for case in ('sp', 'expanded', 'cp'):
    g = json.loads((Path(sys.argv[1]) / case / 'graph.json').read_text())
    print(case, '节点数', len(g['operators']), '执行上下文', g['execution'], '诊断', g['issues'])
    if case == 'sp':
        for op in g['operators']:
            if 'norm_post_norm' in op['name'] or 'reducescatter' in op['name']:
                print(op['name'], [v['shape'] for v in op['outputs']], op['work']['calls'])
PY
```

- [Qwen TP4 × DP2](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_parallel.yaml)：查看 `reducescatter`、局部 Norm、`allgather`。主激活由 `[4,2048,3584]` 变为 `[1,2048,3584]` 再恢复。折叠图 22 个节点，展开图 512 个节点；不要拿节点数当调用次数。`--expand` 便于逐层排查，不是加速开关。
- [DeepSeek V3.2](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_cp.yaml)：Prefill 首块 `width=2048`、`seq=512`，是 PCP4 分担查询的结果。`prefill/graph.json` 展示首个 Prefill 块，不能据此推断 Decode 没有 DCP。用 `profile` 的 Decode 行查看 KV 长度及通信。

## 实验 5：专家、混合精度与无图路径

```bash
for case in analyze_shared_ep analyze_mixed_dtype analyze_deepseek_v41 analyze_kimi; do
    llmsim analyze -c "examples/$case.yaml" -o "$OUT/$case"
    llmsim profile -c "examples/$case.yaml" -o "$OUT/$case"
done
```

| 示例 | 去哪里看 | 应发现什么 |
|---|---|---|
| [共享专家池](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_shared_ep.yaml) | Excel 筛选 Decode、`moe_gateup` | 5 条请求，33 个常驻槽位，5.625 个有效专家对，分配 6 行，命中约 4.82。每卡总量约 106.10 GB。 |
| [混合精度](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_mixed_dtype.yaml) | `model.json.dtypes` 与 Excel 输入 dtype | `bf16`、`fp8`、`fp8_e4m3` 并存。这是微型结构例子，不适合作为大模型吞吐宣传。 |
| [DeepSeek V4.1](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_deepseek_v41.yaml) | `report.json` 的 `memory`，随后查稀疏层 | 约 212.91 GB/卡，超过 H200 的 141 GB；图能构建不代表容量可行。 |
| [Kimi 解析示例](https://github.com/ALLINLLM/llm_simulator/blob/master/examples/analyze_kimi.yaml) | 分析报告、热点页的无图说明 | 容量约 266.54 GB/卡，也超限。没有 `graph.json` 是因为只支持解析估算，不是因为超容。 |

排错时先查路径和设备名，再查 `issues`、`fits_single`、实际批量和工作量，最后才调校准系数。换模型时使用新输出目录，避免把上次留下的图当作本次结果。
