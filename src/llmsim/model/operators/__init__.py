# src/llmsim/model/operators/__init__.py
"""算子包统一出口：infershape 驱动器经 create_operator 按 ops_dtype 取实现类。

细粒度 op_type（qkv_proj/mla_q_a/…）经 _ops_dtype_for 归并到 kernel 类，
实例以 name 区分、细粒度标签保留在 attrs["op_type"]。"""
from __future__ import annotations

from .base_operator import (
    OperatorSpec,
    create_operator,
)

from .common_operator import (
    NormOp,
    MoEOp,
    QuantOp,
    ActivationOp,
    RotaryEmbeddingOp,
    IoOp
)

from .matrix_operator import (
    BmmOperator,
    MatmulOperator,
    QuantMatmulOperator,
    GroupMatmulOperator,
    QuantGroupMatmulOperator,
    AttentionOp,
)

from .communication_operator import (
    AllReduceOp, AllGatherOp, SendOp, ReceiveOp,
    DispatchOp, CombineOp, ReduceScatterOp,
)

__all__ = [
    'OperatorSpec', 'create_operator', 'NormOp', 'MoEOp', 'QuantOp', 'ActivationOp',
    'RotaryEmbeddingOp', 'IoOp', 'BmmOperator', 'MatmulOperator', 'QuantMatmulOperator',
    'GroupMatmulOperator', 'QuantGroupMatmulOperator', 'AttentionOp', 'AllReduceOp',
    'AllGatherOp', 'SendOp', 'ReceiveOp', 'DispatchOp', 'CombineOp', 'ReduceScatterOp',
]
