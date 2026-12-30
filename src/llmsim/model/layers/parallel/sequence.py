"""本阶段的 LayerNorm 序列并行布局。只改写新展开的算子，不修改共享层或权重。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

from ...operators import create_operator


@dataclass(frozen=True)
class SequenceLayout:
    batch: int
    seq: int
    size: int
    # 按展开顺序定位，折叠 PP 各段可能复用同名张量。值为 Norm 的残差输入位置。
    pairs: dict[int, tuple[int, ...]]

    @classmethod
    def select(cls, spec):
        """先看 PCP 后的本地 token 数，再用实际 TP 图检查形状、边和重复次数。"""
        par = spec.parallel
        if not par or not par.enable_sp:
            return None
        batch, seq = spec.tensors['x_pos'].shape
        size = par.sp_size_for(prefill=spec.prefill, tokens=batch * seq)
        if size == 1:
            return None
        tensors = spec.tensors
        # 按最近一次写入确定消费者。折叠 PP 各段同名的中间值并非同一个分支。
        ops = spec.operators
        producer, uses = {}, Counter()
        for i, op in enumerate(ops):
            for name in op.inputs:
                if name in producer:
                    uses[producer[name]] += 1
            for name in op.outputs:
                producer[name] = i
        pairs = {}
        for i, (ar, norm) in enumerate(pairwise(ops)):
            if not (ar.kernel == 'allreduce' and ar.attrs.get('world_size') == size
                    and len(ar.inputs) == len(ar.outputs) == 1 and norm.kernel == 'norm'
                    and norm.inputs[:1] == ar.outputs and norm.outputs):
                continue
            edge = tensors[ar.outputs[0]]
            if len(edge.shape) != 3 or edge.shape[:2] != [batch, seq]:
                continue
            # 不能删掉其他分支仍在读取的完整 AllReduce 结果。
            if uses[i] != 1:
                continue
            residuals = tuple(j for j, n in enumerate(norm.inputs) if j and not tensors[n].static)
            if (any(tensors[norm.inputs[j]].shape != edge.shape for j in residuals)
                    or any(tensors[name].shape != edge.shape for name in norm.outputs)):
                continue
            pairs[i] = residuals
        return cls(batch, seq, size, pairs) if pairs else None

    def apply(self, groups):
        """保持各算子的层归属；允许相邻层配对，但不越过 PP Send/Receive。"""
        groups = list(groups)
        flat = [(group, op) for group, ops in enumerate(groups) for op in ops]
        result = [[] for _ in groups]
        for i, (group, op) in enumerate(flat):
            if i - 1 in self.pairs:
                continue  # Norm 已与前一条 AllReduce 一起展开
            if i not in self.pairs:
                result[group].append(op)
                continue
            norm_group, norm = flat[i + 1]
            width = [self.batch, self.seq]
            local = [1, self.batch * self.seq // self.size]
            comm_times = op.attrs.get('num_layers', 1)
            norm_times = norm.attrs.get('num_layers', comm_times)
            comm_attrs = dict(world_size=self.size, sp_size=self.size, num_layers=comm_times,
                              communication_ops_axis=1, token_shape=width)
            output_attrs = dict(comm_attrs, num_layers=norm_times)
            # 残差是本地视图，不作为第二份集合通信载荷。静态 affine 权重不切分。
            for j in self.pairs[i]:
                source = norm.inputs[j]
                norm.inputs[j] = f'{source}_{norm.name}_sp'
                result[group].append(_residual_view(op, source, norm.inputs[j], local, comm_times))
            shard = op.name + '_sp'
            result[group].append(create_operator(op.name + '_sp', 'reducescatter', op.inputs,
                                                 [shard], comm_attrs, layer=op.layer))
            norm.inputs[0] = shard
            targets = norm.outputs
            norm.outputs = [f'{norm.name}_{name}_sp' for name in targets]
            norm.attrs['sp_size'] = self.size
            result[norm_group].append(norm)
            # Norm 的每个动态输出都处于局部 token 布局。主归一化输出和
            # residual 输出都必须恢复全局序列，不能用零成本 layout view 伪造全量形状。
            for index, (source, target) in enumerate(zip(norm.outputs, targets, strict=True)):
                name = norm.name + ('_sp' if index == 0 else f'_residual{index}_sp')
                result[norm_group].append(create_operator(name, 'allgather', [source], [target],
                                                          output_attrs, layer=norm.layer))
        return result


def _residual_view(owner, source, target, shape, times):
    return create_operator(f'{owner.name}_{target}', 'io', [source], [target],
                           {'op_type': 'sp_residual_layout', 'token_shape': shape,
                            'num_layers': times}, layer=owner.layer)
