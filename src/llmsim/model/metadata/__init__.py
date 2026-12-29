"""模型配置来源、解析和元数据类型。解析时才选择具体架构。"""
from .dtypes import DTYPE_BYTES, dtype_explicit, resolve_component_dtype
from .quant import QuantSpec
from .attributes import ModelMeta
from .parser import dtype_from_config, extract_model_meta
from .resolver import ModelResolveError, ResolvedModel, load_meta, resolve_model

__all__ = [
    'ModelMeta', 'dtype_explicit', 'resolve_component_dtype', 'dtype_from_config',
    'extract_model_meta', 'ModelResolveError', 'ResolvedModel', 'load_meta', 'resolve_model',
    'DTYPE_BYTES', 'QuantSpec',
]
