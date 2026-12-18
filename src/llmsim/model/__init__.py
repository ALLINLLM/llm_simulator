"""model 子系统对外出口：config.json → ModelMeta 解析核心类型。

ModelSpec / WeightStats / registry 等其余模块按需直接 import，
不在包级 re-export。
"""
from .metadata import ModelMeta, dtype_from_config, extract_model_meta

__all__ = ["ModelMeta", "extract_model_meta", "dtype_from_config"]
