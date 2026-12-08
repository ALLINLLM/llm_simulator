from __future__ import annotations

from dataclasses import dataclass, field

from ..comm.quant import DTYPE_BYTES


@dataclass
class WeightComponent:
    name: str
    params: int
    dtype: str
    bytes: float
    scale_bytes: float = 0.0
    active_params: int = 0
    fixed_dtype: bool = False
    explicit_dtype: bool = False


@dataclass
class WeightStats:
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
    def build(cls, components, mtp_names=(), embed_params=0) -> "WeightStats":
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

    def _dtype_for(self, c: "WeightComponent", quant: str) -> str:
        # spec 4.2：组件 dtype 权威（fixed / 显式配置 / 非 bf16），
        # 否则（默认 bf16 回退）跟随运行时 quant 重算。
        return c.dtype if (c.fixed_dtype or c.explicit_dtype or c.dtype != "bf16") else quant

    def expert_share(self, quant=None) -> tuple[float, float]:
        """(expert_bytes, non_expert_bytes) for EP sharding; quant=None uses c.bytes."""
        expert = non_expert = 0.0
        for c in self.components:
            if quant is None:
                b = c.bytes
            else:
                dt = self._dtype_for(c, quant)
                b = c.params * DTYPE_BYTES.get(dt, 2.0) + c.scale_bytes
            if "expert" in c.name:
                expert += b
            else:
                non_expert += b
        return expert, non_expert

    def bytes_with_quant(self, quant: str) -> float:
        total = 0.0
        for c in self.components:
            dt = self._dtype_for(c, quant)
            total += c.params * DTYPE_BYTES.get(dt, 2.0) + c.scale_bytes
        return total
