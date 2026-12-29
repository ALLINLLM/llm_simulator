# tests/helpers.py
"""测试桥：以 profile 为入口构建 graph / 读取 spec 权重统计（R18 后唯一路径）。"""
from __future__ import annotations

from llmsim.config.config import FrameworkConfig
from llmsim.model.structure import Graph
from llmsim.model.metadata import ModelMeta
from llmsim.model.models import get_profile
from llmsim.model.statistics import WeightStats


def make_profile(meta: ModelMeta, tp_size: int = 1, expand: bool = False):
    cls = getattr(meta, "model_profile_cls", None) or get_profile(
        {"model_type": meta.model_type, "architectures": [meta.architecture]})
    return cls(meta, FrameworkConfig(tp_size=tp_size), expand)


def build_graph(meta: ModelMeta, tp_size: int = 1, expand: bool = False) -> Graph:
    return make_profile(meta, tp_size, expand).graph


def spec_stats(meta: ModelMeta, tp_size: int = 1) -> WeightStats:
    return make_profile(meta, tp_size).spec.weight_stats
