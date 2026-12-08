from __future__ import annotations

from abc import ABC, abstractmethod

from ..stats import WeightStats
from ..metadata import ModelMeta
from ..modelspec import ModelSpec
from ...config.config import ParallelConfig
from ...graph import Graph


class ArchProfile(ABC):
    family: str = "generic"
    spec: ModelSpec | None = None

    def __init__(self, meta:ModelMeta, framework_conf: "FrameworkConfig", expand: bool = False):
        self.meta = meta
        self.framework_conf = framework_conf
        self.spec = self.generic_model_spec(meta, self.framework_conf.tp_size, expand)
        self.graph = Graph(meta=meta, spec=self.spec,
                            tp_size=framework_conf.tp_size, expanded=expand, num_layers=meta.num_hidden_layers)
        
    @staticmethod
    def extract(config: dict) -> dict:
        """Return extra ModelMeta field values parsed from config."""
        return {}
    
    def count(self) -> WeightStats:
        """Per-component parameter/dtype/byte accounting."""
        return self.spec.weight_stats

    def active(self, include_embed: bool = True) -> int:
        """Parameters active for one token."""
        s = self.count()
        return s.active_incl_embed if include_embed else s.active_excl_embed

    @abstractmethod
    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        """KV cache bytes per token per sequence (all layers)."""
    
    @abstractmethod    
    def generic_model_spec(self, meta: ModelMeta, tp_size: int, expand: bool) -> ModelSpec:
        """"generic model spec"""

def create_archprofile_obj(meta: "ModelMeta", framework_config: "FrameworkConfig", expand: bool = False):
    """由 meta.model_profile_cls 构造 ArchProfile（spec 权威入口）。"""
    if meta.model_profile_cls is not None:
        return meta.model_profile_cls(meta, framework_config, expand)
    else:
        raise RuntimeError(f"error current meta.model_profile_cls is None !")
