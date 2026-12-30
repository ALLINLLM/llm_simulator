"""ModelSpec 语义层：Graph 之下的模型结构装配与权重统计派生。

层级为 ModelSpec → DecodeLayerSpec → LayerSpec，权重统一由 LayerSpec 承载
（WeightSpec）；weight_stats / weight_dtype_map / tensor 落位均从 spec 权重
单一来源派生，不再回退 profile 公式。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .ir import TensorSpec

if TYPE_CHECKING:
    from ...backends import HardwareConfig
    from ...config import SamplingConfig
    from ..execution.context import ExecutionContext
    from ..layers.core import DecodeLayerSpec, WeightSpec
    from ..layers.parallel.sequence import SequenceLayout
    from ..operators import OperatorSpec
    from ..statistics.weights import WeightStats
    from .parallel import ParallelConfig


@dataclass
class ModelSpec:
    """语义层模型容器：embed / decode_layers / lm_head 三大块 + 派生统计。

    decode_layers 中每个 DecodeLayerSpec 以 num_layers 记录折叠复制深度；
    tensors 收集权重落位后的静态张量（供 infershape 取 shape），parallel/
    hardware/sampling 为配置快照，随 model.json 一起 dump。
    """
    id: str = ""
    architecture: str = ""
    config_path: str = ""
    embed: list = field(default_factory=list)          # list[LayerSpec]
    decode_layers: list = field(default_factory=list)  # list[DecodeLayerSpec]
    lm_head: list = field(default_factory=list)        # list[LayerSpec]
    tensors: dict = field(default_factory=dict)
    parallel: "ParallelConfig | None" = None
    hardware: "HardwareConfig | None" = None
    sampling: "SamplingConfig | None" = None
    weight_stats: "WeightStats | None" = None
    weight_dtype_map: dict | None = None      # 按权重名（layer_dtype_summary 契约）

    phase: str = "Prefill"
    step: ExecutionContext | None = field(default=None, init=False)
    boundaries: dict = field(default_factory=dict, init=False, repr=False)
    sequence_layout: SequenceLayout | None = field(default=None, init=False, repr=False)

    @property
    def prefill(self) -> bool:
        return self.phase == "Prefill"

    def add_embed(self, layers) -> None:
        if isinstance(layers, (list, tuple)):
            self.embed.extend(layers)
        else:
            self.embed.append(layers)

    def add_lm_head(self, layers) -> None:
        if isinstance(layers, (list, tuple)):
            self.lm_head.extend(layers)
        else:
            self.lm_head.append(layers)

    def add_decode_layer(self, layer: DecodeLayerSpec) -> None:
        self.decode_layers.append(layer)

    def for_phase(self, *, phase: str, parallel=None) -> "ModelSpec":
        """从公共模型模板构造独立的阶段规格。

        阶段拓扑在这里确定；执行 step 只在后续绑定，不再由 Graph 导出阶段
        临时决定 Prefill/Decode。深复制避免阶段专用层修改共享权重或 attrs。
        """
        if phase not in ("Prefill", "Decode"):
            raise ValueError(f"未知模型阶段: {phase}")
        spec = copy.deepcopy(self)
        spec.phase = phase
        spec.parallel = parallel or self.parallel
        spec.step = None
        spec.boundaries = {}
        spec.sequence_layout = None
        spec.tensors = {
            name: tensor for name, tensor in spec.tensors.items()
            if tensor.static
        }
        spec.decode_layers = [
            block.for_phase(prefill=phase == "Prefill", parallel=spec.parallel)
            for block in spec.decode_layers
        ]
        return spec

    def bind_step(self, meta, step):
        from ..layers.parallel.context import collectives
        self.sequence_layout = None
        self.step = step
        self.boundaries = {}
        if self.parallel:
            for edge in collectives(meta, self.parallel, step):
                self.boundaries.setdefault(edge.boundary, []).append(edge)

    def operator_groups(self):
        """图和 model.json 共用同一次布局展开规则，保留各层折叠次数。"""
        groups = self._base_groups()
        if self.parallel and self.parallel.pp_size > 1:
            from ..layers.parallel.pipeline import bind_stage_tensors
            groups = bind_stage_tensors(groups)
        yield from self.sequence_layout.apply(groups) if self.sequence_layout else groups

    def _base_groups(self):
        from ..layers.parallel.context import execution_layout, prefill_layout

        def expand(layers, name, block=None):
            ops = block.operators if block else [op for layer in layers for op in layer.op_specs()]
            for op in ops:
                if op.layer is None:
                    op.layer = name
            if self.prefill and self.parallel and self.parallel.pcp_size > 1:
                ops = list(prefill_layout(ops, self.parallel, block))
            if self.step and self.parallel:
                ops = list(execution_layout(ops, self.parallel, self.step, self.boundaries))
            return ops

        yield expand(self.embed, 'embed')
        for block in self.decode_layers:
            yield expand(block.sub_layers, block.name, block)
        yield expand(self.lm_head, 'lm_head')

    @property
    def operators(self) -> list[OperatorSpec]:
        return [op for group in self.operator_groups() for op in group]

    def _iter_weights(self):
        """逐 (layer, weight, 复制倍数) 遍历 embed / decode_layers / lm_head 权重（R18）。"""
        for l in self.embed:
            w = getattr(l, "weight", None)
            if w is not None:
                yield l, w, 1
        for dl in self.decode_layers:
            for sl in dl.sub_layers:
                w = getattr(sl, "weight", None)
                if w is not None:
                    yield sl, w, dl.num_layers
        for l in self.lm_head:
            w = getattr(l, "weight", None)
            if w is not None:
                yield l, w, 1

    def _add_weight_tensor(self, weight: WeightSpec, dtype: str):
        """weight 落位为静态张量；块量化权重的 scale 随 weight 一起落位
        （R25：scale 形状/dtype 由 WeightSpec.scale_dims/scale_dtype 承载，
        层构造时经 bind_scale 绑定）。"""
        self.tensors.setdefault(weight.name,
            TensorSpec(
                name=weight.name,
                dtype=dtype,
                shape=weight.dims,
                static=True
            )
        )
        if weight.scale_dims or weight.scale_dtype:
            name = f"{weight.name}_scale"
            self.tensors.setdefault(name, TensorSpec(
                name=name,
                dtype=weight.scale_dtype or "fp32",
                shape=[int(d) for d in (weight.scale_dims or ())],
                static=True,
            ))

    def weight_specs(self):
        """去重展开的全部 WeightSpec（折叠复制经 num_layers 在统计中体现）。

        norm 缩放（NormLayer 自带权重）不在此列——它们只在 generate_weight_stats
        聚合进组件 kind，不作为逐权重实体对外列出。
        """
        from ..layers.core import NormLayer, WeightSpec
        for layer, w, _times in self._iter_weights():
            if isinstance(layer, NormLayer):
                continue
            if isinstance(w, WeightSpec):
                yield w
            else:
                yield from (sw for sw in w if isinstance(sw, WeightSpec))

    def generate_weight_stats(self, meta):
        """绑定静态张量，按原始层顺序把权重交给统一的模型统计入口。"""
        from ..layers.core import NormLayer, WeightSpec
        from ..metadata.dtypes import resolve_component_dtype
        from ..statistics.weights import WeightStats

        # 同一组件优先使用计算权重的精度，避免 Norm 的 BF16 覆盖它。
        entries = []
        compute_seeds, norm_seeds = {}, {}
        for layer, weights, repeats in self._iter_weights():
            seeds = norm_seeds if isinstance(layer, NormLayer) else compute_seeds
            if isinstance(weights, WeightSpec):
                weights = (weights,)
            for weight in weights:
                if isinstance(weight, WeightSpec):
                    seeds.setdefault(weight.kind or 'layers', weight.dtype)
                    entries.append((layer, weight, repeats))

        seeds = {**norm_seeds, **compute_seeds}
        self.weight_dtype_map = {}
        parameters = []
        for layer, weight, repeats in entries:
            if weight.buffer:
                # 旋转表等只生成张量，不计为参数。
                self._add_weight_tensor(weight, weight.dtype)
                continue
            kind = weight.kind or f"{layer.kernel}.{weight.name.split('.')[-1]}"
            dtype = resolve_component_dtype(meta, kind, seeds.get(kind, weight.dtype))
            self.weight_dtype_map[weight.name] = dtype
            self._add_weight_tensor(weight, dtype)
            parameters.append((kind, weight, repeats, dtype))
        self.weight_stats = WeightStats.from_weights(meta, parameters)


def layer_dtype_summary(spec: "ModelSpec") -> dict[str, str]:
    """聚合 spec 中 WeightSpec 的 (权重名, dtype)。"""
    return spec.weight_dtype_map or {}


def dump_spec_json(spec: "ModelSpec", *, parallel=None, hardware=None,
                   sampling=None, num_layers: int | None = None) -> dict:
    """ModelSpec → model.json 三层层级 dump（embed_ops / layers / lm_head_ops），
    附 dtype 汇总与 parallel / hardware / sampling 配置快照。"""
    from dataclasses import asdict

    def asdict_or_none(x):
        return asdict(x) if x is not None else {}

    def oplist(ops):
        return [{"name": o.name, "op_type": o.op_type, "inputs": list(o.inputs),
                 "outputs": list(o.outputs), "layer": o.layer,
                 **({'sp_size': o.attrs['sp_size']} if 'sp_size' in o.attrs else {})} for o in ops]

    embed, *blocks, lm_head = spec.operator_groups()
    return {
        "id": spec.id,
        "architecture": spec.architecture,
        "config_path": spec.config_path,
        "num_layers": num_layers if num_layers is not None else len(spec.decode_layers),
        "parallel": asdict_or_none(parallel or spec.parallel),
        "hardware": asdict_or_none(hardware or spec.hardware),
        "sampling": asdict_or_none(sampling or spec.sampling),
        "embed_ops": oplist(embed),
        "lm_head_ops": oplist(lm_head),
        "layers": [{"name": dl.name, "depth": dl.depth, "layer_type": dl.layer_type,
                    "num_layers": dl.num_layers, "operators": oplist(ops)}
                   for dl, ops in zip(spec.decode_layers, blocks)],
        "dtypes": layer_dtype_summary(spec),
    }
