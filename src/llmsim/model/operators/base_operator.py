# src/llmsim/model/operators/base_operator.py
"""OperatorSpec 基类与 Op 注册表：infer 三件套（shapes/flops/memory）统一入口。

口径约定：FLOPs 计 MAC×2（乘加各算一次）；infer_memory 只算数据搬运
（读输入 + 读权重 + 写输出，不含激活驻留），由 Model 汇总。
子类定义 kernel 字符串后经 __init_subclass__ 自动注册，create_operator 按
ops_dtype 归类（_ops_dtype_for）选类构造。"""
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any
from functools import reduce

from ..metadata.dtypes import DTYPE_BYTES
from .expert_load import ExpertLoad


class OperatorSpec(ABC):
    """统一 infer_shapes/infer_flops/infer_memory 的算子基类。

    ops_dtype 决定计算行为类别（matmul/bmm/attention/moe/norm/activation/io），
    name 唯一标识实例；更细的布局（如 qkv_proj）经 attrs["op_type"] 保留。
    """
    kernel: str = None
    expert_load: ExpertLoad | None = None  # 仅当前展开的算子绑定本次路由的不可变统计

    def __init__(self, name: str, ops_dtype: str, inputs: list[str] | None = None,
                 outputs: list[str] | None = None, attrs: dict[str, Any] | None = None,
                 layer: str | None = None, certainty: str = "template"):
        # 算子名 = name + "_" + kernel（kernel 即归类实现类；
        # 更细粒度布局经 attrs["op_type"] 保留）
        self.name = f"{name}_{self.kernel}"
        self.ops_dtype = ops_dtype
        self.inputs = list(inputs or [])
        self.outputs = list(outputs or [])
        self.attrs = dict(attrs or {})
        self.layer = layer
        self.certainty = certainty
        
        # init None
        self.in_shapes = []
        self.in_dtypes = []
        self.out_shapes = []
        self.out_dtypes = []
        
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _op_registry.register(cls)

    @property
    def op_type(self) -> str:
        return str(self.attrs.get("op_type") or self.ops_dtype)

    def output_dtype(self, index):
        return self.attrs.get('output_dtype', 'bf16')

    def bind_runtime(self, tensors, step):
        source = self.attrs.get('expert_source')
        if source and (tensor := tensors.get(source)) and tensor.expert_load is not None:
            self.expert_load = tensor.expert_load
            self.attrs.update(self.expert_load.as_attrs())

    def output_load(self, name, shape, step):
        return None

    def arity(self) -> tuple[int | None, int | None]:
        """(期望输入数, 期望输出数)；None 表示不约束。"""
        return (len(self.inputs), len(self.outputs))

    def __eq__(self, other) -> bool:
        # 保持旧具体 dataclass 的值语义：两次独立构造的等价算子实例相等
        # （builder / dump 依赖 list.index / == 判断）。
        if not isinstance(other, OperatorSpec):
            return NotImplemented
        return (self.name, self.kernel, self.inputs, self.outputs, self.attrs,
                self.layer, self.certainty) == (
            other.name, other.kernel, other.inputs, other.outputs, other.attrs,
            other.layer, other.certainty)

    __hash__ = object.__hash__

    @staticmethod
    def _b_s(in_shapes) -> tuple[int, int]:
        """取首个输入的 (batch, seq) 两维，各算子共用。"""
        a = in_shapes[0]
        return int(a[0]), int(a[1])

    def _add_shape_dtype_info(self, in_shapes: list[list[int]], in_dtypes: list[str],
                     out_shapes: list[list[int]], out_dtypes: list[str]):
        """缓存 infer 阶段的形状/dtype，供 dump 与 traffic 统计回读。"""
        self.in_shapes = in_shapes
        self.in_dtypes = in_dtypes
        self.out_shapes = out_shapes
        self.out_dtypes = out_dtypes

    @abstractmethod
    def infer_shapes(self, in_shapes: list[list[int]]) -> list[list[int]]:
        """输入 tensor shape 列表 → 输出 tensor shape 列表（长度=len(outputs)）。"""

    @abstractmethod
    def infer_flops(self, in_shapes: list[list[int]], ctx: dict | None = None) -> float:
        """ctx: {"tokens": int, "kv_len": int}（decode 阶段由驱动器提供；
        缺省则按 prefill：query=key=seq）。"""

    def infer_memory(self, in_shapes: list[list[int]], in_dtypes: list[str],
                     out_shapes: list[list[int]], out_dtypes: list[str]) -> int:
        """访存量（R19）：读入+写出字节；带权重的子类并入 attrs weight_dims×weight_dtype。"""
        self._add_shape_dtype_info(in_shapes, in_dtypes, out_shapes, out_dtypes)
        total = 0.0
        for shp, dt in zip(in_shapes, in_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        for shp, dt in zip(out_shapes, out_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        
        return int(total)


class OpRegistry:
    """ops_dtype（kernel 串）→ 算子实现类 的全局注册表。

    子类定义即注册（__init_subclass__ 钩子），create_operator / Layer 层
    均按此键取实现；键是归类类别而非实例名。"""
    def __init__(self):
        self._ops: dict[str, OperatorSpec] = {}

    def register(self, meta: OperatorSpec) -> None:
        # 键取类属性 kernel；同名后注册者覆盖（允许测试侧替换实现）
        self._ops[meta.kernel] = meta

    def get(self, kernel: str) -> OperatorSpec | None:
        return self._ops.get(kernel)

    def all(self) -> dict[str, OperatorSpec]:
        return dict(self._ops)
    
    def get_all_ops_dtype(self) -> set:
        return set(self._ops.keys())

    def deregister(self, kernel: str) -> None:
        self._ops.pop(kernel, None)


_op_registry = OpRegistry()


def create_operator(name: str, ops_dtype: str, inputs: list[str] | None = None,
                    outputs: list[str] | None = None, attrs: dict[str, Any] | None = None,
                    layer: str | None = None) -> OperatorSpec:
    """工厂：ops_dtype 命中注册表则直接按其取类，否则先经 _ops_dtype_for
    归并（qkv_proj→matmul 等），再构造实例——调用方无需感知 kernel 类。"""
    if ops_dtype in _op_registry.get_all_ops_dtype():
        kernel_name = ops_dtype
    else:
        kernel_name = _ops_dtype_for(ops_dtype)
    cls = _op_registry.get(kernel_name)
    if cls is None:
        raise ValueError(f"unknown ops_dtype: {kernel_name!r} "
                         f"(known: {_op_registry.get_all_ops_dtype()})")
    return cls(name, ops_dtype, inputs, outputs, attrs, layer)

def _ops_dtype_for(op_type: str) -> str:
    """kernel 字符串 → ops_dtype 归类（细粒度 op_type → 10 类的映射统一入口）。"""
    if op_type in ("matmul", "mla_q_a", "mla_q_b", "mla_kv_a", "mla_kv_b", "mla_o_proj",
                   "qkv_proj", "o_proj", "gateup_proj", "down_proj",
                   "dense_ffn", "mtp_proj", "lm_head", "moe_router",
                   "quant_matmul", "quant_group_matmul"):
        return "matmul"
    if op_type == "quant":
        return "quant"
    if op_type in ("allreduce", "allgather", "send", "receive",
                   "dispatch", "combine", "reducescatter"):
        return "communication"
    if op_type in ("attention", "attn", "attn_mla", "sparse_attn"):
        return "attention"
    if op_type in ("moe", "moe_experts", "hash_moe_router"):
        return "moe"
    if op_type in ("norm", "rmsnorm", "layernorm"):
        return "norm"
    if op_type in ("activation",
                   "silu_mul", "gelu", "residual_add", "hc_combine",
                   "hyper_head", "attn_sink"):
        return "activation"
    if op_type == "rope":
        return "rope"
    if op_type in ("io", "embedding", "softmax", "split", "indexer_q", "indexer_k",
                   "indexer_score", "indexer_topk", "compressor_csa", "compressor_hca",
                   "hc_expand", "hc_collapse", "grouped_o_a", "o_b", "mtp_block", "reshape", 
                   "transpose", "concat"):
        return "io"
    if op_type == "bmm":
        return "bmm"
    return "io"