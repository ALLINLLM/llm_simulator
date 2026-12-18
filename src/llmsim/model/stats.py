"""WeightStats / WeightComponent 权重统计聚合。

ModelSpec.generate_weight_stats 按 WeightSpec.kind 归并出组件列表后在此
汇总为双口径（含/不含 embedding）激活参数与全量字节数，是显存估算与
[weights] 报告的数据来源。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..comm.quant import DTYPE_BYTES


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


@dataclass
class WeightStats:
    """全模型权重统计：全量/主模型参数、字节数与 MoE 激活双口径。

    active_incl_embed / active_excl_embed 对应含/不含 embedding 与 lm_head
    的激活参数口径——FLOPs 按含 embedding 估算，激活占比分析常用后者。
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

    def _dtype_for(self, c: "WeightComponent", quant: str) -> str:
        # spec 4.2：组件 dtype 权威（fixed / 显式配置 / 非 bf16），
        # 否则（默认 bf16 回退）跟随运行时 quant 重算。
        return c.dtype if (c.fixed_dtype or c.explicit_dtype or c.dtype != "bf16") else quant

    def bytes_with_quant(self, quant: str) -> float:
        """按运行时 quant 方法重算字节数；dtype 权威组件（fixed/显式/非 bf16）
        保持自身 dtype，仅默认 bf16 回退组件跟随 quant。"""
        total = 0.0
        for c in self.components:
            dt = self._dtype_for(c, quant)
            total += c.params * DTYPE_BYTES.get(dt, 2.0) + c.scale_bytes
        return total
