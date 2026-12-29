"""图和模型规格、并行拓扑及合法性；注册表在 structure.registry。"""
from .ir import Graph, TensorSpec, link_tensors
from .parallel import LayoutError, ParallelConfig, validate_parallel
from .spec import ModelSpec, dump_spec_json, layer_dtype_summary

__all__ = [
    'Graph', 'TensorSpec', 'link_tensors', 'ModelSpec', 'dump_spec_json', 'layer_dtype_summary',
    'LayoutError', 'ParallelConfig', 'validate_parallel',
]
