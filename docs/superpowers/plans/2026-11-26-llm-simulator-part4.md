# llmsim 实现计划 — Part 4（Tasks 15-16：CLI + 文档 + wheel 验证）

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> 接 `2026-11-26-llm-simulator.md`。规范见 `docs/superpowers/specs/2026-11-26-llm-simulator-design.md`。

执行前确认已完成 Task 1-14。

---

### Task 15: CLI（analyze / list-backends / gen-deploy / infershape）

**Files:**
- Create: `src/llmsim/cli/__init__.py`
- Create: `src/llmsim/cli/main.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: 全部前序模块
- Produces:
  - `main(argv: list[str] | None = None) -> int`
  - 子命令：
    - `analyze -c cfg.yaml -o outdir [--trace] [--expand] [--cpu-yaml] [--gpu-yaml] [--calib-yaml]`
    - `list-backends [--gpu-yaml]`
    - `gen-deploy -c cfg.yaml [--shell] [-o outdir]`
    - `infershape -c cfg.yaml -o outdir [--trace] [--expand]`
  - analyze/infershape 输出：`report.txt`、`report.yaml`、`report.json`、`graph.json`、`graph.dot`
  - gen-deploy --shell 写 `deploy.sh`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_cli.py
import json
from llmsim.cli.main import main
from llmsim.util.io import dump_yaml

CFG = {
    "model": "__PLACEHOLDER__",
    "backend": "h200",
    "cpu": {"us_per_token_cpu": 1.0},
    "framework": {"name": "vllm", "chunked_prefill": {"enabled": True, "chunk_size_tokens": 256},
                  "tp_size": 1},
    "infer": {"input_tokens": 32, "output_tokens": 16},
}

def make_cfg(tmp_path, model_dir):
    c = dict(CFG); c["model"] = str(model_dir)
    p = tmp_path / "cfg.yaml"
    dump_yaml(c, p)
    return p

def _write_local_model(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
           "num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 4,
           "intermediate_size": 256, "vocab_size": 1000, "max_position_embeddings": 512,
           "torch_dtype": "bfloat16"}
    (d / "config.json").write_text(json.dumps(cfg))
    return d

def test_analyze_writes_outputs(tmp_path):
    model_dir = _write_local_model(tmp_path)
    cfg = make_cfg(tmp_path, model_dir)
    out = tmp_path / "out"; out.mkdir()
    rc = main(["analyze", "-c", str(cfg), "-o", str(out)])
    assert rc == 0
    assert (out / "report.txt").exists()
    assert (out / "graph.json").exists()
    assert (out / "graph.dot").exists()
    data = json.loads((out / "graph.json").read_text())
    assert data["tp_size"] == 1

def test_infershape_writes(tmp_path):
    model_dir = _write_local_model(tmp_path)
    cfg = make_cfg(tmp_path, model_dir)
    out = tmp_path / "o2"; out.mkdir()
    rc = main(["infershape", "-c", str(cfg), "-o", str(out), "--expand"])
    assert rc == 0 and (out / "graph.json").exists()

def test_list_backends():
    rc = main(["list-backends"])
    assert rc == 0

def test_gen_deploy_shell(tmp_path):
    model_dir = _write_local_model(tmp_path)
    cfg = make_cfg(tmp_path, model_dir)
    rc = main(["gen-deploy", "-c", str(cfg), "--shell", "-o", str(tmp_path)])
    assert rc == 0 and (tmp_path / "deploy.sh").exists()
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_cli.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 cli/main.py**

```python
# src/llmsim/cli/__init__.py
```

```python
# src/llmsim/cli/main.py
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .. import __version__
from ..backends import get_gpu, list_backend_names, load_cpu_overhead
from ..deploy.generator import DeployPlan, deploy_plan_to_text, gen_deploy
from ..graph.builder import build_graph
from ..graph.dump import dump_dot, dump_json
from ..graph.infershape import infer_shapes
from ..model.resolver import load_meta, resolve_model
from ..sim.config import SimConfig, sim_config_from_dict
from ..sim.engine import analysis_to_dict, issue_levels, run_analysis
from ..sim.memory import load_calibration
from ..util.io import OptionalDependencyError, dump_json as dump_json_path, dump_yaml, format_gb, load_yaml


def _sim_from_cfg(cfg, gpu_yaml=None, cpu_yaml=None) -> SimConfig:
    sc = sim_config_from_dict(cfg)
    if gpu_yaml:
        sc.gpu_yaml = gpu_yaml
    if cpu_yaml:
        sc.cpu = load_cpu_overhead(cpu_yaml)
    return sc


def _report_text(result) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append(f"llmsim analysis — {result.meta.architecture}")
    lines.append("=" * 60)
    lines.append(f"model: {result.meta.model_type} | params ~{result.meta.n_params:,} | dtype {result.fw.quant}")
    lines.append(f"gpu backend: {result.gpu.name} "
                 f"({result.gpu.tflops_bf16:.0f} TFLOPS bf16, {result.gpu.mem_bw_gbps:.0f} GB/s, "
                 f"{result.gpu.vram_per_card_gb:.0f} GB/card)")
    lines.append(f"framework: {result.fw.framework} | tp={result.fw.tp_size} pp={result.fw.pp_size} "
                 f"| chunked_prefill={result.fw.chunked_prefill.enabled} "
                 f"(chunk={result.fw.chunked_prefill.chunk_size_tokens})")
    lines.append("-" * 60)
    lines.append("[memory]")
    m = result.memory
    lines.append(f"  weights   : {format_gb(m.weights_gb)}")
    lines.append(f"  kv cache  : {format_gb(m.kv_cache_gb)}")
    lines.append(f"  activation: {format_gb(m.activation_gb)}")
    lines.append(f"  overhead  : {format_gb(m.overhead_gb)}")
    lines.append(f"  total     : {format_gb(m.total_gb)} vs {format_gb(m.vram_per_card_gb)}/card")
    lines.append(f"  fits single card: {m.fits_single} | cards needed: {m.cards_needed}")
    lines.append("[compute]")
    c = result.compute
    lines.append(f"  prefill flops : {c.prefill_flops / 1e12:.2f} TFLOPs")
    lines.append(f"  prefill time  : {c.prefill_time_s * 1000:.1f} ms")
    lines.append(f"  TTFT          : {c.ttft_s * 1000:.1f} ms")
    lines.append(f"  TPOT          : {c.tpot_ms:.2f} ms")
    lines.append(f"  throughput    : {c.throughput_tps:.1f} tokens/s (decode)")
    lines.append(f"  bound         : {'GPU' if c.gpu_bound else 'CPU'}")
    for w in result.warnings:
        lines.append(f"[warn] {w}")
    return "\n".join(lines)


def _build_and_infer(sc, meta, expand):
    g = build_graph(meta, tp_size=sc.framework.tp_size, expand=expand)
    issues = infer_shapes(g, batch=2, seq=sc.infer.input_tokens)
    return g, issues


def _write_outputs(outdir, g, issues, result=None):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dump_json(g, outdir, issues)
    dump_dot(g, outdir)
    if result is not None:
        dump_yaml(analysis_to_dict(result), outdir / "report.yaml")
        dump_json_path(analysis_to_dict(result), outdir / "report.json")
        (outdir / "report.txt").write_text(_report_text(result))


def _cmd_analyze(args) -> int:
    cfg = load_yaml(args.config)
    sc = _sim_from_cfg(cfg, args.gpu_yaml, args.cpu_yaml)
    resolved = resolve_model(cfg["model"], sources=("local", "huggingface", "modelscope"))
    meta = load_meta(resolved)
    gpu = get_gpu(sc.backend_name, yaml_path=sc.gpu_yaml)
    g, issues = _build_and_infer(sc, meta, expand=args.expand)
    calib = load_calibration(sc.calib_yaml)
    result = run_analysis(meta, sc.framework, gpu, sc.cpu, sc.infer, calib, issues)
    _write_outputs(args.outdir, g, issues, result)
    levels = issue_levels(issues)
    print(_report_text(result))
    print(f"[graph] issues: {levels}")
    print(f"[written] {Path(args.outdir) / 'report.txt'}, graph.json, graph.dot")
    return 0


def _cmd_infershape(args) -> int:
    cfg = load_yaml(args.config)
    sc = _sim_from_cfg(cfg, args.gpu_yaml, args.cpu_yaml)
    resolved = resolve_model(cfg["model"], sources=("local", "huggingface", "modelscope"))
    meta = load_meta(resolved)
    g, issues = _build_and_infer(sc, meta, expand=args.expand)
    _write_outputs(args.outdir, g, issues)
    for i in issues:
        print(f"[{i.level}] {i.op}: {i.message}")
    levels = issue_levels(issues)
    print(f"total issues: {levels}")
    print(f"[written] {Path(args.outdir) / 'graph.json'}, graph.dot")
    return 0


def _cmd_list_backends(args) -> int:
    print("known GPU backends:")
    for name in list_backend_names():
        spec = get_gpu(name)
        print(f"  {name:<8} {spec.name:<14} "
              f"{spec.tflops_bf16:>7.0f} TFLOPS  {spec.mem_bw_gbps:>5.0f} GB/s  "
              f"{spec.vram_per_card_gb:>5.1f} GB")
    return 0


def _cmd_gen_deploy(args) -> int:
    cfg = load_yaml(args.config)
    sc = _sim_from_cfg(cfg, args.gpu_yaml, args.cpu_yaml)
    resolved = resolve_model(cfg["model"], sources=("local", "huggingface", "modelscope"))
    meta = load_meta(resolved)
    plan = gen_deploy(cfg.get("model"), meta, sc.framework, framework=args.framework)
    print("=" * 60)
    print(f"framework: {plan.framework}")
    print("command:")
    print("  " + plan.command)
    for n in plan.notes:
        print(f"# {n}")
    if args.shell:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        sh = outdir / "deploy.sh"
        sh.write_text(f"#!/usr/bin/env bash\n{plan.command}\n"
                      + "".join(f"# {n}\n" for n in plan.notes))
        print(f"[written] {sh}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llmsim",
        description="LLM deployment modeling & analysis for vLLM/sglang")
    p.add_argument("--version", action="version", version=f"llmsim {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="run full analysis (report + graph)")
    a.add_argument("-c", "--config", required=True)
    a.add_argument("-o", "--outdir", default=".")
    a.add_argument("--trace", action="store_true")
    a.add_argument("--expand", action="store_true")
    a.add_argument("--gpu-yaml")
    a.add_argument("--cpu-yaml")
    a.add_argument("--calib-yaml")
    a.set_defaults(func=_cmd_analyze)

    i = sub.add_parser("infershape", help="build graph + infer shapes + dump")
    i.add_argument("-c", "--config", required=True)
    i.add_argument("-o", "--outdir", default=".")
    i.add_argument("--trace", action="store_true")
    i.add_argument("--expand", action="store_true")
    i.add_argument("--gpu-yaml")
    i.add_argument("--cpu-yaml")
    i.set_defaults(func=_cmd_infershape)

    l = sub.add_parser("list-backends", help="list known GPU backends")
    l.add_argument("--gpu-yaml")
    l.set_defaults(func=_cmd_list_backends)

    d = sub.add_parser("gen-deploy", help="generate vLLM/sglang launch command")
    d.add_argument("-c", "--config", required=True)
    d.add_argument("--framework", choices=["vllm", "sglang"], default=None)
    d.add_argument("--shell", action="store_true")
    d.add_argument("-o", "--outdir", default=".")
    d.add_argument("--gpu-yaml")
    d.add_argument("--cpu-yaml")
    d.set_defaults(func=_cmd_gen_deploy)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except OptionalDependencyError as e:
        print(f"error: optional dependency missing: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - CLI boundary
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_cli.py -q`
Expected: 4 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/cli tests/test_cli.py
git commit -m "feat: add llmsim CLI (analyze/infershape/list-backends/gen-deploy)"
```

---

### Task 16: examples + README + wheel 构建验证

**Files:**
- Create: `README.md`
- Create: `examples/analyze_qwen.yaml`
- Create: `examples/analyze_local.yaml`
- Verify: wheel build

**Interfaces:**
- Produces: 可直接运行的示例配置与文档；`pip wheel`/`python -m build` 产物 `dist/llmsim-0.1.0-py3-none-any.whl`

- [ ] **Step 1: 写文档与示例**

```markdown
# README.md

# llmsim

基于 vLLM / sglang 的大模型部署建模分析工具。

特性：
- 部署性能建模（TTFT/TPOT/吞吐/显存），支持不同并发方式与框架优化（连续批处理、chunked prefill、TP/PP、投机解码、前缀缓存、量化）
- 内置 GPU 后端目录：910B / H20 / H200 / B200，支持自定义规格；可配置 CPU 调度开销
- 模型路径解析：本地目录 → HuggingFace → ModelScope 兜底（只下载 config.json，不拉全量权重）
- 计算图重建 + infershape + 单卡结构核查（JSON IR / DOT dump）
- 生成 vLLM / sglang 部署命令

安装：
```bash
pip install -e .            # 开发安装
pip install .[hub,modelscope]  # 联网下载支持
python -m build             # 构建 wheel (dist/llmsim-*.whl)
```

使用：
```bash
llmsim list-backends
llmsim analyze -c examples/analyze_qwen.yaml -o out/
llmsim gen-deploy -c examples/analyze_qwen.yaml --shell -o out/
llmsim infershape -c examples/analyze_qwen.yaml -o out/ --expand
```

## GPU 规格数值说明
预设数值为公开规格近似，可在 `src/llmsim/config/gpu_backends.yaml` 或自定义 YAML 中修改，
并通过 `--gpu-yaml` 传入。910B 为昇腾，H20/H200/B200 为 NVIDIA。

## 模型下载策略
`resolve_model` 优先本地；本地未命中时依次尝试 HuggingFace、ModelScope，
仅下载 `config.json`（`config_only=True`），据此提取架构超参与参数量。

## 校准
`sim/memory.py` 读取 `config/calibration.yaml`（利用率/通信/碎片系数），
可用真实 benchmark 数据更新以提升准确度。

## 测试
```bash
python -m pytest
```
联网用例标 `network`、torch trace 用例标 `trace`，默认跳过。
```

```yaml
# examples/analyze_qwen.yaml
# 联网示例：本地未命中时经 HF/ModelScope 下载 config.json
model: "Qwen/Qwen2.5-7B-Instruct"
backend: h200
cpu:
  num_sched_cores: 8
  sched_cost_us_per_step: 50.0
  us_per_token_cpu: 1.0
framework:
  name: vllm
  tp_size: 1
  pp_size: 1
  batch:
    num_requests: 100
    max_num_seqs: 64
    max_num_batched_tokens: 8192
  chunked_prefill:
    enabled: true
    chunk_size_tokens: 2048
  spec_decode:
    enabled: false
    num_spec_tokens: 3
    draft_hit_rate: 0.8
  prefix_caching:
    enabled: true
    prefix_hit_ratio: 0.0
  quant: bf16
infer:
  input_tokens: 512
  output_tokens: 256
```

```yaml
# examples/analyze_local.yaml
# 本地模型目录示例
model: "/path/to/your/model_dir"   # 含 config.json
backend: 910b
cpu:
  num_sched_cores: 16
  sched_cost_us_per_step: 30.0
  us_per_token_cpu: 1.5
framework:
  name: sglang
  tp_size: 2
  pp_size: 1
  chunked_prefill: {enabled: true, chunk_size_tokens: 4096}
  quant: fp8
infer:
  input_tokens: 1024
  output_tokens: 512
```

- [ ] **Step 2: 运行全部测试**

Run: `python -m pytest -q`
Expected: 全部通过（联网/trace 标记用例被 collect 但 skip）

- [ ] **Step 3: 构建并安装 wheel 验证 CLI**

Run:
```bash
python -m pip install build -q || true
python -m build 2>/dev/null || pip wheel . -w dist
python -m pip install --force-reinstall -q dist/llmsim-0.1.0-py3-none-any.whl
llmsim list-backends
```
Expected:
- `dist/` 下出现 `llmsim-0.1.0-py3-none-any.whl`
- `llmsim list-backends` 输出 4 个以上预设后端

- [ ] **Step 4: 提交**

```bash
git add README.md examples
git commit -m "docs: add README and example configs; verify wheel build"
```

---

## 收尾检查（执行完后对照）

- [ ] 5 项需求全部有对应可运行代码与测试：
  1. 建模（sim）+ 并发/优化开关（chunked prefill 等）+ 部署命令 → Task 10-14
  2. GPU 后端预设 + CPU 调度开销 → Task 2
  3. model path + HF/ModelScope 只下 config.json → Task 4
  4. wheel 打包 → Task 1 + 16
  5. 图结构 + infershape + dump（JSON/DOT）+ 单卡结构核查 → Task 5-9
- [ ] `python -m pytest -q` 绿
- [ ] wheel 可安装，`llmsim list-backends` 可用
