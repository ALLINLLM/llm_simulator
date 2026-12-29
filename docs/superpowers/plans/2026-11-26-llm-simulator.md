# llmsim 实现计划

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建 `llmsim` Python 包：基于 vLLM/sglang 的 LLM 部署建模分析工具（性能预估 + 计算图/infershape + 部署命令生成 + HF/ModelScope 兜底下载），打包为 wheel。

**Architecture:** src 布局的单包，内聚模块：`backends`（GPU/CPU 规格）、`model`（元数据+解析器）、`graph`（IR/重建/infershape/dump/trace）、`sim`（显存/计算/引擎）、`deploy`（命令生成）、`cli`、`util`。模板重建计算图（含通用降级）+ 解析公式性能建模 + calibration 系数。

**Tech Stack:** Python >=3.10, pyyaml, setuptools (src 布局), pytest; 可选依赖 huggingface_hub / modelscope / torch。

**规范:** `docs/superpowers/specs/2026-11-26-llm-simulator-design.md`

## 任务索引

| # | 任务 | 文件（主/分部分） |
|---|------|------------------|
| 1 | 项目骨架+打包+默认配置+util/io | 本文档 Tasks 1-4 |
| 2 | GPU 后端与 CPU 规格目录 | 本文档 |
| 3 | 模型元数据提取与参数量估算 | 本文档 |
| 4 | 模型路径解析（本地/HF/MSC） | 本文档 |
| 5 | 图 IR | part2 |
| 6 | 图重建（模板+通用+TP） | part2 |
| 7 | infershape 引擎+校验 | part2 |
| 8 | 图 dump（JSON+DOT） | part2 |
| 9 | 可选 torch trace | part2 |
| 10 | sim 配置 dataclass | part3 |
| 11 | 显存模型 | part3 |
| 12 | 计算模型 | part3 |
| 13 | sim 引擎 | part3 |
| 14 | 部署命令生成 | part3 |
| 15 | CLI | part4 |
| 16 | examples + README + wheel 验证 | part4 |

执行顺序按任务索引；`part2/3/4` 位于 `docs/superpowers/plans/` 同目录，文件名 `2026-11-26-llm-simulator-part2.md` 等。

## Global Constraints

- Python >=3.10；数据类模块使用 `from __future__ import annotations`。
- 打包：`pyproject.toml` setuptools，src 布局，包名 `llmsim`，入口点 `llmsim=llmsim.cli.main:main`。
- 默认配置文件位于 `src/llmsim/config/*.yaml`（包内数据），用户可用 CLI `--*yaml` 覆盖。
- 运行时唯一硬依赖：`pyyaml`。网络（hf/modelscope）与 torch 为可选依赖，缺失时抛 `OptionalDependencyError`。
- 联网用例标 `@pytest.mark.network`，torch 用例标 `@pytest.mark.trace`，默认跳过。
- 生产代码不加注释（除必要 docstring）；统一 dataclass + 类型注解。
- 核心函数名在任务间严格一致（见各任务 Interfaces 块）。
- 每个任务 TDD：失败测试→实现→通过→commit。

---

### Task 1: 项目骨架 + 打包 + 默认配置数据 + util/io

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/llmsim/__init__.py`
- Create: `src/llmsim/config/gpu_backends.yaml`
- Create: `src/llmsim/config/cpu_scheduler.yaml`
- Create: `src/llmsim/config/calibration.yaml`
- Create: `src/llmsim/util/__init__.py`
- Create: `src/llmsim/util/io.py`
- Test: `tests/test_io.py`

**Interfaces:**
- Produces:
  - `llmsim.__version__` (str)
  - `llmsim.util.io.load_yaml(path) -> dict`
  - `llmsim.util.io.dump_yaml(obj, path) -> Path`
  - `llmsim.util.io.dump_json(obj, path) -> Path`
  - `llmsim.util.io.dataclass_dict(obj, depth=0) -> dict`
  - `llmsim.util.io.pkg_config_path(name) -> Path`
  - `llmsim.util.io.format_gb(gb) -> str`
  - `llmsim.util.io.load_yaml_merge(*paths) -> dict`
  - `llmsim.util.io.OptionalDependencyError(Exception)`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_io.py
from pathlib import Path
from dataclasses import dataclass, field
from llmsim.util.io import (
    load_yaml, dump_yaml, dump_json, dataclass_dict, pkg_config_path,
    format_gb, load_yaml_merge,
)

@dataclass
class Inner:
    a: int = 1

@dataclass
class Outer:
    name: str = "x"
    inner: Inner = field(default_factory=Inner)
    items: list = field(default_factory=lambda: [1, 2])

def test_pkg_config_path():
    p = pkg_config_path("gpu_backends.yaml")
    assert p.exists() and p.suffix == ".yaml"

def test_yaml_roundtrip(tmp_path):
    f = tmp_path / "a.yaml"
    dump_yaml({"k": 1, "n": ["x", "y"]}, f)
    assert load_yaml(f) == {"k": 1, "n": ["x", "y"]}

def test_json_roundtrip(tmp_path):
    f = tmp_path / "b.json"
    dump_json({"k": 2}, f)
    assert load_yaml(f) == {"k": 2}

def test_yaml_merge(tmp_path):
    a = tmp_path / "a.yaml"; b = tmp_path / "b.yaml"
    dump_yaml({"gpu": "a", "x": 1}, a); dump_yaml({"gpu": "b", "y": 2}, b)
    assert load_yaml_merge(a, b) == {"gpu": "b", "x": 1, "y": 2}

def test_dataclass_dict():
    assert dataclass_dict(Outer()) == {"name": "x", "inner": {"a": 1}, "items": [1, 2]}

def test_format_gb():
    assert format_gb(1.0) == "1.00 GB"
    assert format_gb(1.5e-3) == "1.50 MB"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_io.py -q`
Expected: FAIL (ImportError: no module `llmsim`)

- [ ] **Step 3: 创建骨架、打包与默认配置**

```python
# src/llmsim/__init__.py
__version__ = "0.1.0"
```

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "llmsim"
version = "0.1.0"
description = "LLM deployment modeling/analysis for vLLM & sglang: perf estimate, graph/infershape, deploy cmd generation"
readme = "README.md"
requires-python = ">=3.10"
dependencies = ["pyyaml>=6.0"]

[project.optional-dependencies]
hub = ["huggingface_hub>=0.23"]
modelscope = ["modelscope>=1.15"]
trace = ["torch>=2.1"]
dev = ["pytest>=7.4", "build>=1.0"]

[project.scripts]
llmsim = "llmsim.cli.main:main"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
llmsim = ["config/*.yaml"]

[tool.pytest.ini_options]
pythonpath = ["src"]
markers = [
  "network: requires network (hf/modelscope)",
  "trace: requires torch + local model",
]
```

```gitignore
# .gitignore
__pycache__/
*.pyc
*.egg-info/
build/
dist/
.venv/
.pytest_cache/
*.whl
.superpowers/
```

```yaml
# src/llmsim/config/gpu_backends.yaml
backends:
  910b:
    name: "Ascend 910B"
    tflops_bf16: 376.0
    tflops_fp16: 376.0
    tflops_fp8_mult: 2.0
    tflops_int8_mult: 2.0
    mem_bw_gbps: 1600.0
    vram_per_card_gb: 64.0
    interconnect_bw_gbps: 392.0
  h20:
    name: "NVIDIA H20"
    tflops_bf16: 148.0
    tflops_fp16: 148.0
    tflops_fp8_mult: 2.0
    tflops_int8_mult: 2.0
    mem_bw_gbps: 4000.0
    vram_per_card_gb: 96.0
    interconnect_bw_gbps: 900.0
  h200:
    name: "NVIDIA H200"
    tflops_bf16: 989.0
    tflops_fp16: 989.0
    tflops_fp8_mult: 2.0
    tflops_int8_mult: 2.0
    mem_bw_gbps: 4800.0
    vram_per_card_gb: 141.0
    interconnect_bw_gbps: 900.0
  b200:
    name: "NVIDIA B200"
    tflops_bf16: 2250.0
    tflops_fp16: 2250.0
    tflops_fp8_mult: 2.0
    tflops_int8_mult: 2.0
    mem_bw_gbps: 8000.0
    vram_per_card_gb: 192.0
    interconnect_bw_gbps: 1800.0
```

```yaml
# src/llmsim/config/cpu_scheduler.yaml
num_sched_cores: 8
sched_cost_us_per_step: 50.0
us_per_token_cpu: 1.0
```

```yaml
# src/llmsim/config/calibration.yaml
utilization:
  default: 0.45
  per_framework:
    vllm: 0.45
    sglang: 0.48
  per_backend: {}
attention_coef: 1.0
tp:
  comm_coef: 0.06
pp:
  util_penalty: 0.9
fragmentation:
  kv_frag_ratio: 0.05
  act_overhead_ratio: 0.15
decode_weights_bounded: true
spec_decode:
  max_speedup: 3.0
prefix_caching:
  save_ratio: 0.9
dtype_bytes:
  bf16: 2
  fp16: 2
  fp32: 4
  fp8: 1
  int8: 1
  int4: 0.5
```

```python
# src/llmsim/util/__init__.py
from .io import (
    OptionalDependencyError, dataclass_dict, dump_json, dump_yaml,
    format_gb, load_yaml, load_yaml_merge, pkg_config_path,
)

__all__ = ["OptionalDependencyError", "dataclass_dict", "dump_json", "dump_yaml",
           "format_gb", "load_yaml", "load_yaml_merge", "pkg_config_path"]
```

```python
# src/llmsim/util/io.py
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any


class OptionalDependencyError(RuntimeError):
    """Raised when an optional dependency (hf/modelscope/torch) is not installed."""


def _to_path(p: str | Path) -> Path:
    return Path(p)


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml
    return yaml.safe_load(_to_path(path).read_text())


def load_yaml_merge(*paths: str | Path) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for p in paths:
        merged.update(load_yaml(p))
    return merged


def dump_yaml(obj: dict, path: str | Path) -> Path:
    import yaml
    p = _to_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(obj, sort_keys=False))
    return p


def dump_json(obj: dict, path: str | Path) -> Path:
    p = _to_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def dataclass_dict(obj: Any, depth: int = 0) -> Any:
    if depth > 12:
        return {"__truncated__": True}
    if isinstance(obj, dict):
        return {k: dataclass_dict(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [dataclass_dict(v, depth + 1) for v in obj]
    if isinstance(obj, tuple):
        return [dataclass_dict(v, depth + 1) for v in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: dataclass_dict(v, depth + 1) for k, v in asdict(obj).items()}
    return obj


def pkg_config_path(name: str) -> Path:
    return Path(files("llmsim").joinpath("config", name))  # type: ignore[arg-type]


def format_gb(gb: float) -> str:
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    return f"{gb * 1024:.2f} MB"
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_io.py -q`
Expected: 6 passed

- [ ] **Step 5: 提交**

```bash
git add pyproject.toml .gitignore src tests
git commit -m "feat: scaffold llmsim package with defaults and util/io"
```

---

### Task 2: GPU 后端与 CPU 规格目录

**Files:**
- Create: `src/llmsim/backends/__init__.py`
- Create: `src/llmsim/backends/spec.py`
- Create: `src/llmsim/backends/catalog.py`
- Test: `tests/test_backends.py`

**Interfaces:**
- Consumes: `llmsim.util.io.pkg_config_path`, `load_yaml`
- Produces:
  - `GPUSpec` dataclass: `name:str, tflops_bf16:float, tflops_fp16:float, tflops_fp8_mult:float=2.0, tflops_int8_mult:float=2.0, mem_bw_gbps:float, vram_per_card_gb:float, interconnect_bw_gbps:float=900.0, extra:dict`；方法 `effective_tflops(dtype:str)->float`
  - `CpuOverheadSpec` dataclass: `num_sched_cores:int=8, sched_cost_us_per_step:float=50.0, us_per_token_cpu:float=1.0`；方法 `sched_step_seconds()`, `per_token_cpu_seconds()`
  - `load_gpu_catalog(yaml_path=None) -> dict[str, GPUSpec]`
  - `get_gpu(name, catalog=None, yaml_path=None) -> GPUSpec`（未找到抛 `ValueError`）
  - `load_cpu_overhead(yaml_path=None) -> CpuOverheadSpec`
  - `GPU_CATALOG: dict[str, GPUSpec]`
  - `list_backend_names() -> list[str]`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_backends.py
import pytest
from llmsim.backends import GPU_CATALOG, list_backend_names
from llmsim.backends.catalog import load_gpu_catalog, get_gpu, load_cpu_overhead

def test_presets_present():
    names = set(list_backend_names())
    assert {"910b", "h20", "h200", "b200"} <= names

def test_gpu_spec_fields():
    g = get_gpu("h200")
    assert g.vram_per_card_gb == 141.0
    assert g.mem_bw_gbps > 0 and g.tflops_bf16 > 0

def test_effective_tflops():
    g = get_gpu("h200")
    assert g.effective_tflops("bf16") == pytest.approx(g.tflops_bf16)
    assert g.effective_tflops("fp8") == pytest.approx(g.tflops_bf16 * g.tflops_fp8_mult)
    assert g.effective_tflops("int4") == pytest.approx(g.tflops_bf16 * g.tflops_int8_mult)

def test_custom_yaml_overrides(tmp_path):
    p = tmp_path / "gpu.yaml"
    p.write_text("backends:\n  custom: {tflops_bf16: 100, tflops_fp16: 100, "
                 "mem_bw_gbps: 3000, vram_per_card_gb: 80, interconnect_bw_gbps: 400}\n")
    cat = load_gpu_catalog(p)
    assert get_gpu("custom", cat).tflops_bf16 == 100

def test_missing_gpu_raises():
    with pytest.raises(ValueError):
        get_gpu("nope-gpu")

def test_cpu_overhead_defaults():
    cpu = load_cpu_overhead()
    assert cpu.num_sched_cores == 8
    assert cpu.sched_step_seconds() == 50.0 / 1e6
    assert cpu.per_token_cpu_seconds() == 1.0 / 1e6
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_backends.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 spec 与 catalog**

```python
# src/llmsim/backends/__init__.py
from .catalog import GPU_CATALOG, get_gpu, list_backend_names, load_cpu_overhead, load_gpu_catalog
from .spec import CpuOverheadSpec, GPUSpec

__all__ = ["GPUSpec", "CpuOverheadSpec", "GPU_CATALOG", "get_gpu",
           "load_gpu_catalog", "load_cpu_overhead", "list_backend_names"]
```

```python
# src/llmsim/backends/spec.py
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GPUSpec:
    name: str
    tflops_bf16: float
    tflops_fp16: float
    tflops_fp8_mult: float = 2.0
    tflops_int8_mult: float = 2.0
    mem_bw_gbps: float = 0.0
    vram_per_card_gb: float = 0.0
    interconnect_bw_gbps: float = 900.0
    extra: dict = field(default_factory=dict)

    def effective_tflops(self, dtype: str) -> float:
        if dtype in ("bf16", "fp16"):
            return self.tflops_bf16
        if dtype == "fp8":
            return self.tflops_bf16 * self.tflops_fp8_mult
        if dtype in ("int8", "int4"):
            return self.tflops_bf16 * self.tflops_int8_mult
        return self.tflops_bf16


@dataclass
class CpuOverheadSpec:
    num_sched_cores: int = 8
    sched_cost_us_per_step: float = 50.0
    us_per_token_cpu: float = 1.0

    def sched_step_seconds(self) -> float:
        return self.sched_cost_us_per_step / 1e6

    def per_token_cpu_seconds(self) -> float:
        return self.us_per_token_cpu / 1e6
```

```python
# src/llmsim/backends/catalog.py
from __future__ import annotations

from .spec import CpuOverheadSpec, GPUSpec
from ..util.io import load_yaml, load_yaml_merge, pkg_config_path

_KNOWN_FIELDS = {"tflops_bf16", "tflops_fp16", "tflops_fp8_mult", "tflops_int8_mult",
                 "mem_bw_gbps", "vram_per_card_gb", "interconnect_bw_gbps"}


def load_gpu_catalog(yaml_path=None) -> dict[str, GPUSpec]:
    if yaml_path:
        base = load_yaml(yaml_path)
        raw = base.get("backends", {})
        if not raw:
            base = load_yaml_merge(pkg_config_path("gpu_backends.yaml"), yaml_path)
            raw = base.get("backends", {})
    else:
        raw = load_yaml(pkg_config_path("gpu_backends.yaml")).get("backends", {})
    out: dict[str, GPUSpec] = {}
    for key, cfg in raw.items():
        if not isinstance(cfg, dict):
            continue
        extra = {k: v for k, v in cfg.items() if k not in _KNOWN_FIELDS}
        out[key] = GPUSpec(
            name=cfg.get("name", key),
            tflops_bf16=float(cfg.get("tflops_bf16", 0.0)),
            tflops_fp16=float(cfg.get("tflops_fp16", 0.0)),
            tflops_fp8_mult=float(cfg.get("tflops_fp8_mult", 2.0)),
            tflops_int8_mult=float(cfg.get("tflops_int8_mult", 2.0)),
            mem_bw_gbps=float(cfg.get("mem_bw_gbps", 0.0)),
            vram_per_card_gb=float(cfg.get("vram_per_card_gb", 0.0)),
            interconnect_bw_gbps=float(cfg.get("interconnect_bw_gbps", 900.0)),
            extra=extra,
        )
    return out


def load_cpu_overhead(yaml_path=None) -> CpuOverheadSpec:
    data = load_yaml(yaml_path) if yaml_path else load_yaml(pkg_config_path("cpu_scheduler.yaml"))
    return CpuOverheadSpec(
        num_sched_cores=int(data.get("num_sched_cores", 8)),
        sched_cost_us_per_step=float(data.get("sched_cost_us_per_step", 50.0)),
        us_per_token_cpu=float(data.get("us_per_token_cpu", 1.0)),
    )


GPU_CATALOG: dict[str, GPUSpec] = load_gpu_catalog()


def get_gpu(name: str, catalog=None, yaml_path=None) -> GPUSpec:
    if catalog is None:
        catalog = GPU_CATALOG if yaml_path is None else load_gpu_catalog(yaml_path)
    key = name.lower()
    if key not in catalog:
        raise ValueError(f"unknown GPU backend '{name}'; known: {sorted(catalog)}")
    return catalog[key]


def list_backend_names() -> list[str]:
    return sorted(GPU_CATALOG)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_backends.py -q`
Expected: 6 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/backends tests/test_backends.py
git commit -m "feat: add GPU/CPU backend catalog with presets"
```

---

### Task 3: 模型元数据提取与参数量估算

**Files:**
- Create: `src/llmsim/model/__init__.py`
- Create: `src/llmsim/model/metadata.py`
- Test: `tests/test_metadata.py`

**Interfaces:**
- Produces:
  - `ModelMeta` dataclass: `architecture:str, model_type:str, num_hidden_layers:int, hidden_size:int, num_attention_heads:int, num_key_value_heads:int, head_dim:int, intermediate_size:int, vocab_size:int, max_position_embeddings:int, dtype:str='bf16', num_experts:int|None=None, num_experts_per_tok:int|None=None, num_shared_experts:int=0, moe_intermediate_size:int|None=None, n_params:int=0, config_path:str=''`；只读属性 `is_moe:bool`
  - `extract_model_meta(config: dict, config_path:str='') -> ModelMeta`（多键 fallback；缺失必填抛 `ValueError`）
  - `estimate_num_params(meta: ModelMeta) -> int`
  - `dtype_from_config(config: dict) -> str`
  - `DTYPE_BYTES: dict[str,float]`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_metadata.py
import pytest
from llmsim.model.metadata import extract_model_meta, estimate_num_params, dtype_from_config

LLAMA = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "num_hidden_layers": 32,
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "intermediate_size": 11008,
    "vocab_size": 32000,
    "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16",
    "head_dim": 128,
}

def test_basic_meta():
    m = extract_model_meta(LLAMA)
    assert m.architecture == "LlamaForCausalLM"
    assert m.num_hidden_layers == 32
    assert m.num_key_value_heads == 8
    assert m.head_dim == 128
    assert m.dtype == "bf16"
    assert not m.is_moe

def test_gqa_head_dim_fallback():
    cfg = dict(LLAMA); cfg.pop("head_dim"); cfg.pop("num_key_value_heads")
    m = extract_model_meta(cfg)
    assert m.num_key_value_heads == 32
    assert m.head_dim == 4096 // 32

def test_missing_required_raises():
    with pytest.raises(ValueError):
        extract_model_meta({"model_type": "llama"})

def test_moe_meta():
    cfg = dict(LLAMA)
    cfg.update({"num_local_experts": 8, "num_experts_per_tok": 2,
                "moe_intermediate_size": 1408, "num_shared_experts": 0})
    m = extract_model_meta(cfg)
    assert m.is_moe and m.num_experts == 8 and m.num_experts_per_tok == 2

def test_quant_dtype():
    assert dtype_from_config({"quantization_config": {"quant_method": "awq"}}) == "int4"
    assert dtype_from_config({"torch_dtype": "float16"}) == "fp16"
    assert dtype_from_config({"quantization_config": {"quant_method": "fp8"}}) == "fp8"
    assert dtype_from_config({}) == "bf16"

def test_params_dense_sanity():
    m = extract_model_meta(LLAMA)
    n = estimate_num_params(m)
    assert 5.5e9 < n < 6.3e9   # 忠实公式对该GQA配置(kv=8)估算约5.8B

def test_params_moe_less_than_dense():
    dense = extract_model_meta(LLAMA)
    moe_cfg = dict(LLAMA)
    moe_cfg.update({"num_local_experts": 2, "num_experts_per_tok": 2,
                    "moe_intermediate_size": 11008 // 4})
    moe = extract_model_meta(moe_cfg)
    assert estimate_num_params(moe) < estimate_num_params(dense)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_metadata.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 metadata.py**

```python
# src/llmsim/model/__init__.py
from .metadata import ModelMeta, dtype_from_config, estimate_num_params, extract_model_meta

__all__ = ["ModelMeta", "extract_model_meta", "estimate_num_params", "dtype_from_config"]
```

```python
# src/llmsim/model/metadata.py
from __future__ import annotations

from dataclasses import dataclass

DTYPE_BYTES = {"bf16": 2.0, "fp16": 2.0, "fp32": 4.0, "fp8": 1.0, "int8": 1.0, "int4": 0.5}


def _iget(cfg: dict, *keys, default=None):
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return default


@dataclass
class ModelMeta:
    architecture: str
    model_type: str
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    dtype: str = "bf16"
    num_experts: int | None = None
    num_experts_per_tok: int | None = None
    num_shared_experts: int = 0
    moe_intermediate_size: int | None = None
    n_params: int = 0
    config_path: str = ""

    @property
    def is_moe(self) -> bool:
        return self.num_experts is not None and self.num_experts > 0


def dtype_from_config(config: dict) -> str:
    q = config.get("quantization_config") or {}
    method = (q.get("quant_method") or "").lower()
    if method in ("awq", "gptq", "autoawq"):
        return "int4"
    if method in ("fp8", "fbgemm_fp8"):
        return "fp8"
    if method in ("int8", "bitsandbytes", "smoothquant"):
        return "int8"
    td = (config.get("torch_dtype") or "").lower()
    if td in ("float16", "fp16", "half"):
        return "fp16"
    if "32" in td:
        return "fp32"
    return "bf16"


def extract_model_meta(config: dict, config_path: str = "") -> ModelMeta:
    required = {
        "num_hidden_layers": ("num_hidden_layers", "n_layer"),
        "hidden_size": ("hidden_size", "n_embd", "d_model"),
        "num_attention_heads": ("num_attention_heads", "n_head"),
        "vocab_size": ("vocab_size", "n_vocab"),
    }
    vals: dict = {}
    for field_name, keys in required.items():
        v = _iget(config, *keys)
        if v is None:
            raise ValueError(f"missing required config key for '{field_name}': {keys}")
        vals[field_name] = int(v)

    hidden = vals["hidden_size"]
    heads = vals["num_attention_heads"]
    kv_heads = _iget(config, "num_key_value_heads", "n_head_kv")
    kv_heads = heads if kv_heads is None or int(kv_heads) <= 0 else int(kv_heads)
    head_dim = int(_iget(config, "head_dim", "kv_channels") or (hidden // heads))
    intermediate = int(_iget(config, "intermediate_size", "n_inner") or (hidden * 4))
    max_pos = int(_iget(config, "max_position_embeddings", "n_positions", "seq_length") or 2048)
    archs = config.get("architectures") or [config.get("model_type", "Unknown")]
    architecture = archs[0] if isinstance(archs, list) else str(archs)
    model_type = str(config.get("model_type", architecture.split("For")[0])).lower()

    n_experts = _iget(config, "num_local_experts", "moe_num_experts", "num_experts", "moe_expert_count")
    n_experts = int(n_experts) if n_experts not in (None, 0) else None
    n_pertok = _iget(config, "num_experts_per_tok", "moe_top_k", "top_k")
    n_pertok = int(n_pertok) if n_pertok not in (None, 0) else None
    moe_inter = _iget(config, "moe_intermediate_size", "moe_ffn_dim")
    moe_inter = int(moe_inter) if moe_inter else intermediate
    shared = int(_iget(config, "num_shared_experts") or 0)

    meta = ModelMeta(
        architecture=architecture, model_type=model_type,
        num_hidden_layers=vals["num_hidden_layers"], hidden_size=hidden,
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
        intermediate_size=intermediate, vocab_size=vals["vocab_size"],
        max_position_embeddings=max_pos, dtype=dtype_from_config(config),
        num_experts=n_experts, num_experts_per_tok=n_pertok,
        num_shared_experts=shared, moe_intermediate_size=moe_inter,
        config_path=config_path,
    )
    meta.n_params = estimate_num_params(meta)
    return meta


def estimate_num_params(meta: ModelMeta) -> int:
    h = meta.hidden_size
    ih = meta.intermediate_size
    nh, nkv = meta.num_attention_heads, meta.num_key_value_heads
    kv_ratio = nkv / nh
    attn_per_layer = h * (h + 2 * h * kv_ratio) + h * h
    mlp_per_layer = 3 * h * ih
    if meta.is_moe:
        mi = meta.moe_intermediate_size or ih
        experts = meta.num_experts or 0
        mlp_per_layer = 3 * h * mi * max(experts, 1) + h * max(experts, 1)  # house experts + router
        if (meta.num_shared_experts or 0) > 0:
            mlp_per_layer += 3 * h * ih * meta.num_shared_experts
    norm_per_layer = 2 * h
    per_layer = attn_per_layer + mlp_per_layer + norm_per_layer
    total = meta.vocab_size * h + per_layer * meta.num_hidden_layers + h
    return int(total)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_metadata.py -q`
Expected: 7 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/model tests/test_metadata.py
git commit -m "feat: add model meta extraction and param estimation"
```

---

### Task 4: 模型路径解析（本地/HF/ModelScope 兜底下载）

**Files:**
- Create: `src/llmsim/model/resolver.py`
- Test: `tests/test_resolver.py`

**Interfaces:**
- Consumes: `ModelMeta`, `extract_model_meta`
- Produces:
  - `ResolvedModel` dataclass: `source:str, model_id:str, model_dir:Path, config:dict`；只读属性 `config_path: Path`
  - `ModelResolveError(RuntimeError)`
  - `resolve_model(model: str, *, sources: tuple=("local","huggingface","modelscope"), cache_dir: str|Path|None=None, config_only: bool=True) -> ResolvedModel`
  - `load_meta(resolved: ResolvedModel) -> ModelMeta`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_resolver.py
import json
import pytest
from llmsim.model.resolver import resolve_model, load_meta, ModelResolveError
from llmsim.model.metadata import ModelMeta


def _write_llama(tmp_path):
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 128,
        "num_attention_heads": 8, "intermediate_size": 512,
        "vocab_size": 1000, "max_position_embeddings": 512,
        "torch_dtype": "bfloat16",
    }
    d = tmp_path / "llama-mock"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    return d, cfg


def test_resolve_local_dir(tmp_path):
    d, cfg = _write_llama(tmp_path)
    r = resolve_model(str(d))
    assert r.source == "local"
    assert r.config["hidden_size"] == 128
    m = load_meta(r)
    assert isinstance(m, ModelMeta) and m.num_hidden_layers == 2


def test_resolve_local_file_path(tmp_path):
    d, _ = _write_llama(tmp_path)
    r = resolve_model(str(d / "config.json"))
    assert r.source == "local"


def test_resolve_missing_raises(tmp_path):
    with pytest.raises(ModelResolveError):
        resolve_model("nonexistent-ghost-model-xyz", sources=("local",))
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_resolver.py -q`
Expected: FAIL (ImportError)

- [ ] **Step 3: 实现 resolver.py**

```python
# src/llmsim/model/resolver.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .metadata import ModelMeta, extract_model_meta
from ..util.io import OptionalDependencyError

CONFIG_NAME = "config.json"


class ModelResolveError(RuntimeError):
    pass


@dataclass
class ResolvedModel:
    source: str
    model_id: str
    model_dir: Path
    config: dict

    @property
    def config_path(self) -> Path:
        return self.model_dir / CONFIG_NAME


def _load_config_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ModelResolveError(f"failed to read {path}: {e}") from e


def _local_candidates(model: str) -> list[Path]:
    p = Path(model)
    out: list[Path] = []
    if p.is_file() and p.name == CONFIG_NAME:
        out.append(p.parent)
    if p.is_dir():
        if (p / CONFIG_NAME).is_file():
            out.append(p)
        for sub in p.rglob(CONFIG_NAME):
            out.append(sub.parent)
    return out


def _resolve_local(model: str) -> ResolvedModel | None:
    for d in _local_candidates(model):
        try:
            cfg = _load_config_json(d / CONFIG_NAME)
        except ModelResolveError:
            continue
        return ResolvedModel(source="local", model_id=model, model_dir=d, config=cfg)
    return None


def _resolve_huggingface(model: str, cache_dir: Path | None) -> ResolvedModel | None:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError  # type: ignore
    except ImportError as e:
        raise OptionalDependencyError(
            "huggingface_hub is not installed; install with [hub] extra") from e
    try:
        path = hf_hub_download(repo_id=model, filename=CONFIG_NAME,
                               cache_dir=str(cache_dir) if cache_dir else None)
    except (RepositoryNotFoundError, GatedRepoError):
        return None
    except OSError as e:
        raise ModelResolveError(f"huggingface download failed: {e}") from e
    path = Path(path)
    return ResolvedModel(source="huggingface", model_id=model,
                         model_dir=path.parent, config=_load_config_json(path))


def _resolve_modelscope(model: str, cache_dir: Path | None) -> ResolvedModel | None:
    try:
        from modelscope import snapshot_download  # type: ignore
    except ImportError as e:
        raise OptionalDependencyError(
            "modelscope is not installed; install with [modelscope] extra") from e
    try:
        d = snapshot_download(model_id=model, allow_file_pattern=CONFIG_NAME,
                              cache_dir=str(cache_dir) if cache_dir else None)
    except Exception as e:  # noqa: BLE001 - modelscope raises broad types
        msg = str(e).lower()
        if "not exist" in msg or "not found" in msg:
            return None
        raise ModelResolveError(f"modelscope download failed: {e}") from e
    path = Path(str(d))
    return ResolvedModel(source="modelscope", model_id=model, model_dir=path,
                         config=_load_config_json(path / CONFIG_NAME))


def resolve_model(model: str, *, sources: tuple = ("local", "huggingface", "modelscope"),
                  cache_dir: str | Path | None = None,
                  config_only: bool = True) -> ResolvedModel:
    cache = Path(cache_dir) if cache_dir else None
    handlers = {
        "local": lambda: _resolve_local(model),
        "huggingface": lambda: _resolve_huggingface(model, cache),
        "modelscope": lambda: _resolve_modelscope(model, cache),
    }
    last_err: Exception | None = None
    for src in sources:
        try:
            r = handlers[src]()
        except OptionalDependencyError:
            raise
        except ModelResolveError as e:
            last_err = e
            continue
        if r is not None:
            return r
    raise ModelResolveError(
        f"could not resolve model '{model}' via {sources}"
        + (f": {last_err}" if last_err else ""))


def load_meta(resolved: ResolvedModel) -> ModelMeta:
    return extract_model_meta(resolved.config, config_path=str(resolved.config_path))
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_resolver.py -q`
Expected: 3 passed

- [ ] **Step 5: 提交**

```bash
git add src/llmsim/model/resolver.py tests/test_resolver.py
git commit -m "feat: add model resolver with HF/ModelScope fallback"
```
