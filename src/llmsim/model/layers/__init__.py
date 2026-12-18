"""层定义统一出口：re-export base_layer 的层/权重类型，供 modelspec 等使用。"""
from .base_layer import (
    AttentionLayer, LayerSpec,
    BaseLinearLayer, ReplicateLinearLayer, ColumnParallelLinearLayer, RowParallelLinearLayer,
    MixtureOfExpertsLayer, NormLayer,
    ParallelLmLayer, ParallelSpec, RopeLayer, VocabEmbeddingLayer, WeightSpec,
    DecodeLayerSpec, _KernelLayer,
    _stream,
)

__all__ = [
    "AttentionLayer", "LayerSpec", "BaseLinearLayer", "ReplicateLinearLayer", "ColumnParallelLinearLayer", "RowParallelLinearLayer",
    "MixtureOfExpertsLayer", "NormLayer", "ParallelLmLayer",
    "ParallelSpec", "RopeLayer", "VocabEmbeddingLayer", "WeightSpec",
    "DecodeLayerSpec", "_KernelLayer",
    "_stream", "ModelSpec",
]


def __getattr__(name):
    # ModelSpec 延迟再导出：modelspec 反向依赖本包子模块，急切导入会在
    # modelspec 部分初始化时形成循环（helpers → models → modelspec → layers）。
    if name == "ModelSpec":
        from ..modelspec import ModelSpec
        return ModelSpec
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
