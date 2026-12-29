# 项目清理与全保真恢复设计（需求 18）

> **历史存档**：本文保留当时的设计与接口，不作为当前运行说明。当前硬件字段统一放在 `hardware` 块；参阅[配置指南](../../feature/config/README.md)、[接口迁移表](../../feature/README.md#python-导入迁移表)和[可运行示例](../../training/README.md)。

日期：2026-12-07
状态：已获用户批准
范围：清理冗余代码、修复 HEAD 重构（`66ba96a`）遗留的破损、恢复测试全绿、完善项目结构

## 1. 背景与问题

HEAD 提交 `66ba96a`（"extract common Components"）重组了包结构但留下：

- **23/29 测试文件 import 失败**（引用已删路径：`llmsim.graph.builder`、`llmsim.graph.layers`、`model.profiles`、`model.quant`、`sim.config` 等），仅 6 个文件可收集（29 例）；重构前基线为 157 例通过
- **DeepSeek 全系崩溃**：`model/models/deepseek.py:232` 引用未导入的 `_layer_registry` → `NameError`
- **MoE 全系崩溃**：`model/layers/base_layer.py:202-205` 把 `self.weight` 赋为 list，`op_specs()`（L219/223/232/236）却按单 `WeightSpec` 访问 `.dtype/.dims` → `AttributeError`
- **wheel 打包漏洞**：`comm/`、`config/` 缺 `__init__.py`，`find_packages` 静默排除它们及 `config/*.yaml` 数据
- **约 15 处死代码**：注释掉的 `build_graph`（deepseek.py L115-139）、无调用的 `mla_params`/`moe_params`/`_attention_params`/`infer_rules`/`_active_share`/`_parallel_from_dict`/`_resid_name`/`try_import_torch`、引用已删字段的 `estimate_num_params/estimate_active_params`
- **孤儿模块**：`graph/trace.py`（无调用者）+ CLI `--trace`/`--calib-yaml` 死旗标
- **反转 None-guard**：`sim/memory.py:45-46`（分支若执行必崩）
- **杂项**：重复 import、坏缩进的重复 `generic_model_spec`、`Operator` 别名、`register_op` 装饰器不返回类、stale README、`doc/` 与 `docs/` 分裂

当前只有 dense/generic（Qwen）路径能端到端运行。

## 2. 目标

1. 冗余代码清零（死函数、死模块、注释块、重复实现、未用 import、别名/垫片）
2. DeepSeek V3/V32/V4 与 MoE 端到端恢复，**精度不回退**（全保真方案 A）
3. spec 成为权重唯一权威（R18 语义），删除双路径 fallback
4. 存留测试文件（28 = 29 − test_trace.py）全部通过，用例数不低于重构前基线（157）
5. wheel 打包完整（comm/config + yaml 数据）
6. 文档与目录结构一致（单一 `docs/` 树、README 对齐新结构）

## 3. 方案选择（已批准：方案 A 全保真恢复）

| 方案 | 内容 | 取舍 |
| --- | --- | --- |
| **A（选定）** | 注册 MLA/V4 layer builders，spec 承载全部权重（含 router/MTP/compressor），FLOPs infer-in-class，删全部死公式 | 精度不降、代码最干净；工作量最大（测试迁移各方案都必须做） |
| B 双路径 | 恢复公式 count + worker fallback | 与 R18 矛盾，保留两套权重计算，不"干净" |
| C 激进裁剪 | DeepSeek 用 generic MHA builder | 权重总量失真（MLA ≠ MHA），核心建模价值受损 |

## 4. 目标结构

整体布局不变，仅内部清理：

```
src/llmsim/
├── engine.py            # SIMEngine：write_outputs() 用 self.outdir
├── worker/worker.py     # 无重复 import；删 _spec_carried_weight_stats
├── comm/__init__.py     # 新增：导出 QuantSpec, DTYPE_BYTES
├── config/__init__.py   # 新增：导出 SimConfig 族 + 保证 yaml 打包
├── graph/               # ir / infershape / dump（trace.py 删除）
├── model/
│   ├── models/deepseek.py   # 精简为 extract/for_type/kv_bytes/_schedules/_effective_context/
│   │                        #   _compressor_params/generic_model_spec（薄组装层）
│   ├── models/base.py       # 删 infer_rules/attention_flops/decode_attention_flops
│   ├── models/generic.py    # 显式 import
│   ├── layers/base_layer.py # 修 MoE weight bug；删 _resid_name
│   ├── layers/deepseek_layers.py  # 新增：@register_layer("mla_moe"/"v4_moe")
│   ├── operators/           # 修 register_op；删 Operator 别名
│   ├── metadata.py          # 删 estimate_*/get_profile 透传
│   └── modelspec.py         # weight_dtype_map 正规字段；合并重复 import
├── sim/compute.py       # 删 _active_share；合并 dcp/pcp 分支
├── sim/memory.py        # None-guard → 显式 raise
└── util/io.py           # 删 try_import_torch 与 pop 残留
```

## 5. 关键设计

### 5.1 MixtureOfExpertsLayer 权重修复
- `__init__` 接收 `weight: WeightSpec`（调用方经 `_w()` 已解析 dtype），其 dtype 作为 w13/w2 的 dtype（缺省 bf16），并构造 `w13=[ex, hidden, 2*intermediate]`、`w2=[ex, intermediate, hidden]` 两条 WeightSpec；`hidden_size` 由调用方必传
- `op_specs()` 按各权重取 dtype 与 out-dim（gateup → `2*intermediate`，down → `hidden`）
- MoE FLOPs 对齐 `MoEOp` 契约（`2·tok·topk·3·h·i`），以 `tests/test_compute` 断言为准

### 5.2 DeepSeek builders（`model/layers/deepseek_layers.py`）
- `_mla_moe_decode_layer` → `@register_layer("mla_moe")`；`moe_router` 增加 `router=[ex, h]` WeightSpec
- V4 build 逻辑 → `@register_layer("v4_moe")`（按 `_schedules` 层类型逐层装配）；compressor/indexer/mhc 内核挂 `WeightSpec(params=_compressor_params 公式值)`
- MTP：`generic_model_spec` 追加复用 mla_moe 的 `DecodeLayerSpec(num_layers=n_mtp, layer_type="mtp")`
- `count()/active()` 用基类实现（= spec.weight_stats）

### 5.3 FLOPs infer-in-class（V32/V4）
- `AttentionOp`（attn_mla）新增 `index_topk` attr：decode FLOPs 用 `eff=min(kv_len, index_topk)`；mla builder 装配时写入
- V4 `sparse_attn`/compressor operator 类按 `_effective_context` 语义实现 `infer_flops`（sliding→窗口、csa→压缩率+topk、hca→压缩率）；builder 装配时写入 `sliding_window`/`compress_rates`/`index_topk` attrs

### 5.4 worker / memory
- 删 `_spec_carried_weight_stats`：spec 恒权威，`run_analysis` 直接用 `spec.weight_stats`
- `memory.py`：`weight_stats is None` → `raise ValueError("spec.weight_stats missing …")`

### 5.5 打包与 CLI
- 新增 `comm/__init__.py`、`config/__init__.py`（修复 find_packages + yaml 数据）
- CLI 删 `--trace`、`--calib-yaml` 与注释异常块；`SIMEngine.write_outputs()` 去未用参数
- `register_op()` 装饰器返回被装饰类

## 6. 测试迁移

- 删 `test_trace.py`；23 个失败文件批量修 import 路径
- 语义更新：
  - `estimate_*` 断言 → `profile.spec.weight_stats`
  - profile 级 `attention_flops` 断言 → operator 级（index_topk / 压缩语义）
  - `register_op` 用法修正
  - `test_weights_carry`：改用 `ArchProfile(meta, fw, expand).spec` 验证 DeepSeek 权重承载
  - 删除对已移除字段（`m.n_params`）的设置
- **数值护栏**：V3 全量/激活参数对齐官方数字的断言保留（经 spec 统计）

## 7. 文档与验证

- `doc/skill_vibe.md` → `docs/skill_vibe.md`，删空 `doc/`
- README 重写：目录结构、需求映射对齐新路径；补安装/测试用法
- 验证：`pytest` 全绿；8 个示例 `llmsim analyze` 全通过（含 5 个 DeepSeek）；`python -m build` 后检查 wheel 含 `comm/`、`config/`、yaml
- 按逻辑单元提交 git

## 8. 错误处理

- `memory.py` 缺 stats → 显式 `ValueError`（内部不变量破坏）
- `create_archprofile_obj` 缺 profile → 保留现 `RuntimeError`
- operator 未知 ops_dtype → 现有 `ValueError`（含已知集合）不变
