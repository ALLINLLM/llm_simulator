"""算子向外提供只读工作量。张量为单次视图，工作量已计入重复次数。"""
from __future__ import annotations

from dataclasses import dataclass

from .base_operator import _ops_dtype_for
from .communication_operator import CommOp
from .expert_load import ExpertLoad
from .matrix_operator import AttentionOp, BmmOperator, GroupMatmulOperator

MATRIX, VECTOR, COMM = 'Matrix Core', 'Vector Core', 'Communication'


@dataclass(frozen=True)
class OperatorWork:
    name: str
    layer: str
    op_type: str
    kernel: str
    kind: str
    path: str
    dtype: str
    inputs: tuple
    outputs: tuple
    calls: int
    flops: float
    hbm: float
    wire: float
    sp_size: int
    pp_stage: int
    paired_send: str | None
    expert_load: ExpertLoad | None
    expert_weight_bytes: float | None
    note: str
    context_parallel: bool

    @property
    def attention_work(self):
        return self.kind in ('attention', 'indexer')

    @property
    def pipeline_role(self):
        return self.kernel if self.kernel in ('send', 'receive') else None

    @property
    def accounted_wire(self):
        return self.wire if self.paired_send is None else 0.0

    @property
    def intensity(self):
        return self.flops / self.hbm if self.hbm else None


def measure(op, tensors, *, calls, stage, paired_send=None, quant_override=None):
    """只在算子层解读输入位置、算子类型和存储精度。"""
    def describe(names):
        return tuple((name, tuple(tensors[name].shape), tensors[name].dtype) for name in names)

    inputs, outputs = describe(op.inputs), describe(op.outputs)
    shapes = [list(s) for _, s, _ in inputs]
    out = [list(s) for _, s, _ in outputs]
    args = shapes, [dt for _, _, dt in inputs], out, [dt for _, _, dt in outputs]
    flops = op.infer_flops(shapes)
    hbm = op.infer_memory(*args)
    wire = 0.0
    note = dtype = ''
    kind = _ops_dtype_for(op.ops_dtype)
    cp = op.attrs.get('context_parallel', False)
    if isinstance(op, CommOp):
        path = COMM
        wire = op.infer_traffic(*args)
        if cp:
            note = f"CP 集合通信，组大小 {op.attrs['world_size']}，仅计链路"
        elif paired_send:
            note = f'本地计入接收耗时；E2E 已计入 {paired_send}'
        elif op.expert_load:
            note = (f'单次有效专家对 {op.expert_load.effective_pairs:g}，'
                    f'分配 {op.expert_load.allocated_pairs} 行')
    elif isinstance(op, (BmmOperator, AttentionOp)):
        path = MATRIX
        dtype = op.attrs.get('weight_dtype') or inputs[0][2]
        if dtype == 'bf16' and quant_override and op.kernel in ('matmul', 'group_matmul'):
            dtype = quant_override
        if isinstance(op, AttentionOp):
            kind = 'attention' if op.kernel == 'attention' else 'indexer'
    else:
        path = VECTOR
    return OperatorWork(op.name, op.layer or '', op.op_type, op.kernel, kind, path, dtype,
                        inputs, outputs, calls, flops * calls, hbm * calls, wire * calls,
                        op.attrs.get('sp_size', 1), stage, paired_send, op.expert_load,
                        op.weight_read_bytes * calls if isinstance(op, GroupMatmulOperator) else None,
                        note, cp)
