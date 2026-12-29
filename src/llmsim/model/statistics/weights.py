"""WeightStats / WeightComponent 权重统计聚合。

根据 ModelSpec 已绑定的权重精度和分片统计全量、本地及激活参数，
为容量估算与报告提供同一组组件数据。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..metadata.dtypes import DTYPE_BYTES, dtype_explicit


@dataclass
class WeightComponent:
    """单个组件 kind 的权重聚合条目。

    params 为折叠后的全量参数（已乘 num_layers）；active_params 为 MoE 激活
    口径（未声明时与 params 相同）；bytes 按 kind dtype 计，scale_bytes 为
    块量化 scale 的额外开销（不计入 params）；fixed_dtype/explicit_dtype
    标记该组件 dtype 是否为权威（bytes_with_quant 不再随运行时 quant 重算）。
    """
    name: str
    params: int
    dtype: str
    bytes: float
    scale_bytes: float = 0.0
    active_params: int = 0
    fixed_dtype: bool = False
    explicit_dtype: bool = False
    # 图模型切分后的本地驻留量（未分 PP）；解析模型由 profile 按布局计算。
    card_params: int | None = None
    card_scale_bytes: float = 0.0

    def bytes_with_quant(self, quant: str, *, local: bool = False) -> float:
        dt = self.dtype if (self.fixed_dtype or self.explicit_dtype or self.dtype != "bf16") else quant
        unit = DTYPE_BYTES.get(dt, 2.0)
        if local and self.card_params is not None:
            return self.card_params * unit + self.card_scale_bytes
        return self.params * unit + self.scale_bytes


@dataclass
class WeightStats:
    """全模型权重统计：全量/主模型参数、字节数与 MoE 激活双口径。

    active_excl_embed 仅扣除输入 embedding，保留 lm_head。
    """
    components: list[WeightComponent] = field(default_factory=list)
    total_params: int = 0
    main_params: int = 0
    total_bytes: float = 0.0
    scale_overhead_bytes: float = 0.0
    active_incl_embed: int = 0
    active_excl_embed: int = 0
    active_components: list[dict] = field(default_factory=list)
    active_breakdown: dict = field(default_factory=dict)

    @classmethod
    def from_weights(cls, meta, parameters) -> WeightStats:
        """按组件汇总 (类别、WeightSpec、重复次数、精度)，不再次切分已分片权重。"""
        q = meta.quant
        per_kind: dict[str, int] = {}
        per_kind_card: dict[str, int] = {}
        per_kind_active: dict[str, int] = {}
        dtypes: dict[str, str] = {}
        for kind, sw, times, dt in parameters:
            local = sw.flat_params
            full = sw.full_params if sw.full_params is not None else local
            active = (sw.active_params if sw.active_params is not None else full) * times
            per_kind[kind] = per_kind.get(kind, 0) + full * times
            per_kind_card[kind] = per_kind_card.get(kind, 0) + local * times
            per_kind_active[kind] = per_kind_active.get(kind, 0) + active
            dtypes[kind] = dt
        comps = []
        for kind, params in sorted(per_kind.items()):
            dt = dtypes[kind]
            unit = DTYPE_BYTES.get(dt, 2.0)
            card = per_kind_card[kind]
            b = q.bytes_for(params, dt)
            comps.append(WeightComponent(
                name=kind, params=params, dtype=dt, bytes=b,
                scale_bytes=max(b - params * unit, 0.0),
                card_params=card,
                card_scale_bytes=max(q.bytes_for(card, dt) - card * unit, 0.0),
                active_params=per_kind_active[kind],
                fixed_dtype=(dt == "bf16" and q.method != "bf16"),
                explicit_dtype=dtype_explicit(meta, kind)))
        return cls.build(comps, mtp_names=('mtp',), embed_params=per_kind.get('embed', 0))

    @classmethod
    def build(cls, components, mtp_names=(), embed_params=0) -> "WeightStats":
        """从组件列表聚合；mtp 块计入 total 但从 main_params 中剔除，
        embed_params 用于拆分激活双口径。"""
        total = sum(c.params for c in components)
        mtp = sum(c.params for c in components if c.name in mtp_names)
        active = sum(c.active_params for c in components)
        ac = [c for c in components if getattr(c, "active_params", 0) > 0]
        active_components = [
            {"name": c.name, "params": c.params, "active_params": c.active_params,
             "frac": (c.active_params / active) if active else 0.0}
            for c in ac
        ]
        active_breakdown = {
            c["name"]: {"params": c["params"], "active_params": c["active_params"],
                        "frac": c["frac"]}
            for c in active_components
        }
        return cls(
            components=components,
            total_params=total,
            main_params=total - mtp,
            total_bytes=sum(c.bytes for c in components),
            scale_overhead_bytes=sum(c.scale_bytes for c in components),
            active_incl_embed=active,
            active_excl_embed=active - embed_params,
            active_components=active_components,
            active_breakdown=active_breakdown,
        )

    def bytes_with_quant(self, quant: str, *, local: bool = False) -> float:
        """默认返回全模型字节；图模型 local=True 取 TP/EP 切分后的权重及 Scale。"""
        return sum(c.bytes_with_quant(quant, local=local) for c in self.components)
