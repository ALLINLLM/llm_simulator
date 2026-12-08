from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .operators import OperatorSpec
from ..comm.quant import DTYPE_BYTES
from .layers.base_layer import (
    DecodeLayerSpec,
    MixtureOfExpertsLayer, NormLayer, ParallelLmLayer, VocabEmbeddingLayer,
    LayerSpec, WeightSpec,
)
from ..graph.ir import TensorSpec

if TYPE_CHECKING:
    from .stats import WeightStats
    from ..config.config import HardwareConfig, ParallelConfig, SamplingConfig


@dataclass
class ModelSpec:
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

    @property
    def operators(self) -> list[OperatorSpec]:
        out: list[OperatorSpec] = []
        for l in self.embed:
            for o in l.op_specs():
                if o.layer is None:
                    o.layer = "embed"
                out.append(o)
        for dl in self.decode_layers:
            out.extend(dl.operators)
        for l in self.lm_head:
            for o in l.op_specs():
                if o.layer is None:
                    o.layer = "lm_head"
                out.append(o)
        return out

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
                
    def _add_weight_tensor(self, weight: WeightSpec, dtype:str):
        """把layer weight bias进行张量初始"""
        self.tensors.setdefault(weight.name,
            TensorSpec(
                name=weight.name,
                dtype=dtype,
                shape=weight.dims,
                static=True
            )
        )

    def weight_specs(self):
        """去重展开的全部 WeightSpec（折叠复制经 num_layers 在统计中体现）。

        norm 缩放（NormLayer 自带权重）不在此列——它们只在 generate_weight_stats
        聚合进组件 kind，不作为逐权重实体对外列出。
        """
        for layer, w, _times in self._iter_weights():
            if isinstance(layer, NormLayer):
                continue
            if isinstance(w, WeightSpec):
                yield w
            else:
                yield from (sw for sw in w if isinstance(sw, WeightSpec))

    def generate_weight_stats(self, meta):
        """R18：spec 权威聚合。组件名 = WeightSpec.kind（规范名），active 逐权重。"""
        from .metadata import dtype_explicit, resolve_component_dtype
        from .stats import WeightComponent, WeightStats

        q = meta.quant
        per_kind: dict[str, int] = {}
        per_kind_active: dict[str, int] = {}
        dtypes: dict[str, str] = {}
        by_name: dict[str, str] = {}
        for layer, w, times in self._iter_weights():
            specs = [w] if isinstance(w, WeightSpec) else list(w)
            for sw in specs:
                if not isinstance(sw, WeightSpec):
                    continue
                if sw.buffer:
                    # buffer 表（rope 等）不计入统计，但落 tensor 供 infershape 取 shape
                    self._add_weight_tensor(sw, sw.dtype)
                    continue
                kind = sw.kind or f"{layer.kernel}.{sw.name.split('.')[-1]}"
                params = sw.flat_params * times
                active = (sw.active_params if sw.active_params is not None
                          else sw.flat_params) * times
                per_kind[kind] = per_kind.get(kind, 0) + params
                per_kind_active[kind] = per_kind_active.get(kind, 0) + active
                dt = resolve_component_dtype(meta, kind, sw.dtype)
                dtypes[kind] = dt
                by_name[sw.name] = dt
                self._add_weight_tensor(sw, dt)
        comps = []
        for kind, params in sorted(per_kind.items()):
            dt = dtypes[kind]
            raw = params * DTYPE_BYTES.get(dt, 2.0)
            b = q.bytes_for(params, dt)
            comps.append(WeightComponent(
                name=kind, params=params, dtype=dt, bytes=b,
                scale_bytes=max(b - raw, 0.0),
                active_params=per_kind_active[kind],
                fixed_dtype=(dt == "bf16" and q.method != "bf16"),
                explicit_dtype=dtype_explicit(meta, kind)))
        self.weight_stats = WeightStats.build(comps, mtp_names=("mtp",),
                                              embed_params=per_kind.get("embed", 0))
        self.weight_dtype_map = by_name


def layer_dtype_summary(spec: "ModelSpec") -> dict[str, str]:
    """聚合 spec 中 WeightSpec 的 (权重名, dtype)。"""
    return spec.weight_dtype_map or {}


def dump_spec_json(spec: "ModelSpec", *, parallel=None, hardware=None,
                   sampling=None, num_layers: int | None = None) -> dict:
    from dataclasses import asdict

    def asdict_or_none(x):
        return asdict(x) if x is not None else {}

    def oplist(layers, fallback):
        out = []
        for l in layers:
            for o in l.op_specs():
                out.append({"name": o.name, "op_type": o.op_type,
                            "inputs": list(o.inputs), "outputs": list(o.outputs),
                            "layer": o.layer or fallback})
        return out

    return {
        "id": spec.id,
        "architecture": spec.architecture,
        "config_path": spec.config_path,
        "num_layers": num_layers if num_layers is not None else len(spec.decode_layers),
        "parallel": asdict_or_none(parallel or spec.parallel),
        "hardware": asdict_or_none(hardware or spec.hardware),
        "sampling": asdict_or_none(sampling or spec.sampling),
        "embed_ops": oplist(spec.embed, "embed"),
        "lm_head_ops": oplist(spec.lm_head, "lm_head"),
        "layers": [{"name": dl.name, "depth": dl.depth, "layer_type": dl.layer_type,
                    "num_layers": dl.num_layers, "operators": oplist(dl.sub_layers, dl.name)}
                   for dl in spec.decode_layers],
        "dtypes": layer_dtype_summary(spec),
    }
