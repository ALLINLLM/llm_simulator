# CLI 命令参考

所有命令都从仓库根目录执行。使用下面的命令查看当前版本的完整参数：

```bash
llmsim --help
llmsim <command> --help
```

## `list-backends`

列出内置 GPU/NPU 设备：

```bash
llmsim list-backends
```

使用自定义设备目录：

```bash
llmsim list-backends --gpu-yaml path/to/devices.yaml
```

自定义目录必须包含非空的 `backends` 映射，并且会完整替换内置设备目录。

## `analyze`

生成模型、容量和计算时间分析：

```bash
llmsim analyze \
  --config examples/search.yaml \
  --outdir out/analyze
```

常用参数：

| 参数 | 作用 |
|---|---|
| `-c, --config` | 场景 YAML，必填 |
| `-o, --outdir` | 输出目录，默认当前目录 |
| `--expand` | 展开重复层 |
| `--gpu-yaml` | 覆盖 `hardware.gpu_yaml` |
| `--cpu-yaml` | 覆盖 `hardware.cpu` |

## `profile`

生成算子级 Roofline 估算和 Excel 热点报表：

```bash
llmsim profile \
  -c examples/analyze_parallel.yaml \
  -o out/profile
```

## `infershape`

只生成结构图和 Shape 检查结果：

```bash
llmsim infershape \
  -c examples/analyze_parallel.yaml \
  --expand \
  -o out/shape
```

如果模型只有解析估算路径而没有结构图，命令会返回非零状态。

## `search`

在卡数、延迟和吞吐限制下搜索部署候选：

```bash
llmsim search \
  -c examples/search.yaml \
  --mode both \
  --ranks 1 8 \
  --max-ttft-ms 800 \
  --max-tpot-ms 20 \
  -o out/search
```

搜索只枚举和评估候选，不会启动服务。

## `gen-deploy`

生成 vLLM 或 SGLang 启动命令模板：

```bash
llmsim gen-deploy \
  -c examples/analyze_parallel.yaml \
  --framework vllm
```

只有明确提供 `--shell` 时才写入 `deploy.sh`：

```bash
llmsim gen-deploy \
  -c examples/analyze_parallel.yaml \
  --framework vllm \
  --shell \
  -o out/deploy
```

!!! warning "不要直接执行生成脚本"

    仓库示例包含模型配置但不包含真实权重。生成的命令需要在目标设备、驱动、框架版本、模型路径和网络条件核对后才能进行实机验证。
