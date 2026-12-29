"""层规格、通用组件与并行变换。加载 Decoder 模板时注册 dense / moe。"""

from .attention import AttentionLayer, RopeLayer
from .core import DecodeLayerSpec, LayerSpec, NormLayer, ParallelSpec, WeightSpec
from .decoder import dense_decoder, moe_decoder
from .embedding import ParallelLmLayer, VocabEmbeddingLayer
from .linear import (BaseLinearLayer, ColumnParallelLinearLayer, QKVColumnParallelLinearLayer,
                     ReplicateLinearLayer, RowParallelLinearLayer)
from .moe import MixtureOfExpertsLayer
from .parallel import SequenceLayout

__all__ = [
    "SequenceLayout", "AttentionLayer", "LayerSpec", "BaseLinearLayer", "ReplicateLinearLayer", "ColumnParallelLinearLayer", "RowParallelLinearLayer",
    "MixtureOfExpertsLayer", "NormLayer", "ParallelLmLayer",
    "ParallelSpec", "RopeLayer", "VocabEmbeddingLayer", "WeightSpec",
    "DecodeLayerSpec", "dense_decoder", "moe_decoder",
]
