"""DeepSeek 各组件的默认精度、权重及 Scale 绑定。"""
from ...metadata.dtypes import resolve_component_dtype
from ..core import WeightSpec


def _wdt(meta, kind: str) -> str:
    """组件在无 layer_dtypes 时的默认 dtype（spec 4.1 的 quant.method 层）。"""
    q = meta.quant
    if kind in ("mla", "attention", "dense_ffn", "mlp", "routed_experts", "experts", "mtp"):
        return q.method
    return "bf16"


def make_weight(meta, name: str, dims, kind: str) -> WeightSpec:
    """自然张量形状权重：dtype 按 layer_dtypes > 默认（_wdt）解析，scale 随权重绑定。"""
    w = WeightSpec(name=name, dims=list(dims), kind=kind)
    w.dtype = resolve_component_dtype(meta, kind, _wdt(meta, kind))
    w.bind_scale(meta.quant)   # R25：scale 随 weight 管理
    return w
