# llmsim：大模型推理与部署静态模拟器

llmsim 是一个不下载模型权重、不启动推理引擎的静态建模工具。

它读取模型 `config.json`、硬件规格、并行策略和请求负载，估算：

- 模型参数量与单卡权重容量；
- KV Cache 预留；
- Prefill 和 Decode 的 FLOPs；
- HBM 访存量；
- TP、PP、DP、EP、SP、PCP、DCP 通信；
- TTFT、TPOT、TPS、RPS；
- 合部署与 Prefill/Decode 分离部署；
- 不同 GPU/NPU 设备和并行策略的部署候选。

!!! warning "静态估算边界"

    llmsim 不运行真实模型，不采集 GPU/NPU 硬件计数器，也不保证实机 P99、
    框架兼容性或模型输出质量。

<div class="grid cards" markdown>

-   :material-rocket-launch: **快速开始**

    从安装到第一次分析只需要几条命令。

    [:octicons-arrow-right-24: 开始使用](getting-started.md)

-   :material-school: **对外培训**

    通过原理、实验和部署搜索学习如何解释模拟结果。

    [:octicons-arrow-right-24: 打开培训课程](training/README.md)

-   :material-chip: **硬件后端**

    查看 NVIDIA、AMD、Ascend 设备规格和自定义硬件配置。

    [:octicons-arrow-right-24: 查看后端](feature/backend/README.md)

-   :material-chart-timeline-variant: **部署搜索**

    在卡数、TTFT、TPOT 和 TPS 约束下比较部署方案。

    [:octicons-arrow-right-24: 进入搜索指南](feature/search/README.md)

</div>

## 第一个命令

```bash
uv sync --locked --extra dev
source .venv/bin/activate

export HF_HUB_OFFLINE=1
export MODELSCOPE_OFFLINE=1

llmsim analyze \
  -c examples/search.yaml \
  -o out/quick
```

## 推荐阅读路径

```text
场景配置
  → 模型元数据
  → Layer 与 Operator 图
  → FLOPs / HBM / 通信
  → TTFT / TPOT / TPS
  → 搜索部署候选
  → 上机验证
```

## 项目导航

| 目标 | 文档 |
|---|---|
| 配置模型、硬件和负载 | [场景配置与校准](feature/config/README.md) |
| 理解模型、量化和显存 | [模型指南](feature/model/README.md) |
| 理解算子工作量 | [算子指南](feature/operator/README.md) |
| 配置 TP、PP、DP、EP、SP、PCP、DCP | [并行指南](feature/parallel/README.md) |
| 从 Excel 查找性能热点 | [Profile 指南](feature/profile/README.md) |
| 自动选择部署卡数 | [部署搜索](feature/search/README.md) |
| 学习完整建模流程 | [培训课程](training/README.md) |
