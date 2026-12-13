from __future__ import annotations
from functools import reduce
import copy

from .base_operator import OperatorSpec
from ...comm.quant import DTYPE_BYTES


class NormOp(OperatorSpec):
    kernel: str = "norm"
    def infer_shapes(self, in_shapes):
        return list(in_shapes[:len(self.outputs)])

    def infer_flops(self, in_shapes, ctx=None):
        b, s, h = in_shapes[0]
        return 2.0 * b * (ctx.get("tokens", s) if ctx else s) * h


class ActivationOp(OperatorSpec):
    """gelu/attn_sink…：原样；silu_mul：末维减半；residual_add：取输入 1。"""
    kernel: str = "activation"
    def infer_shapes(self, in_shapes):
        if self.op_type == "silu_mul":
            a = in_shapes[0]
            result = copy.deepcopy(a)
            result[-1] = result[-1]//2
            return [result]
        if self.op_type == "residual_add":
            return [list(in_shapes[1])]
        return [list(in_shapes[0])]

    def infer_flops(self, in_shapes, ctx=None):
        return 0


class RotaryEmbeddingOp(OperatorSpec):
    kernel: str = "rope"
    """rotary"""
    def infer_shapes(self, in_shapes):
        return list(in_shapes[1:len(self.outputs)+1])

    def infer_flops(self, in_shapes, ctx=None):
        return 0
    
    def infer_memory(self, in_shapes: list[list[int]], in_dtypes: list[str],
                         out_shapes: list[list[int]], out_dtypes: list[str]) -> int:
        """访存量（R19）：读入+写出字节；带权重的子类并入 attrs weight_dims×weight_dtype。"""
        super().infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)
        total = 0.0
        for shp, dt in zip(in_shapes[:3], in_dtypes[:3]):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        # weight
        b,s = in_shapes[1][:2]
        rt_weight_shapes = [b*s, in_shapes[3][-1]]
        total += reduce(lambda x, y: x * y, rt_weight_shapes) * DTYPE_BYTES.get(in_dtypes[2], 2.0)
        for shp, dt in zip(out_shapes, out_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        return int(total)


class IoOp(OperatorSpec):
    """embedding/compressor/indexer/hc 等：逐 op_type 固定形状，缺省原样。"""
    kernel: str = "io"
    zero_memory_kernel = [
        "split", "reshape", "transpose", "unsqueeze", "squeeze", "expand"
    ]
    def infer_shapes(self, in_shapes):
        a = in_shapes[0]
        b, s = self._b_s(in_shapes)
        op = self.op_type
        if op == "embedding":
            hidden = in_shapes[1][-1]
            return [[b, s, hidden]]
        if op == "index_array":
            attr_axis = self.attrs.get("axis", [])
            lens = len(a)
            axis = [ax+lens if ax < 0 else ax for ax in attr_axis]
            shapes = self.attrs.get("shapes", [])
            results = copy.deepcopy(a)
            for idx, value in enumerate(axis):
                results[value] = shapes[idx]
            return [results]
        if op == "split":
            assert len(in_shapes) == 1, "only support one input"
            axis = self.attrs.get("axis", -1)
            if axis < 0:
                axis += len(in_shapes[0])
            split_ratio = self.attrs.get("split_ratio", [1])
            axis_sum = reduce(lambda x,y:x+y, split_ratio)
            results = [a[:axis] + [int((a[axis]*r)/axis_sum)] + a[axis+1:] for r in split_ratio]
            return results
        if op == "reshape":
            axis = self.attrs.get("axis", [])
            shapes = self.attrs.get("shapes", [])
            results = copy.deepcopy(a)
            dims = len(results)
            for sub_axis, sub_shape in zip(axis, shapes):
                if sub_axis[-1] < 0:
                    sub_axis = [dim + v for v in sub_axis]
                assert dims > sub_axis[-1], f"axis set error, please set again!"
                results[sub_axis[0]:sub_axis[-1]+1]=sub_shape
            return [results]
        if op == "transpose":
            permute = self.attrs.get("permute", [])
            results = []
            for _, p in enumerate(permute):
                results.append(a[p])
            return [results]
        if op == "concat":
            axis = self.attrs.get("axis", [])
            results = copy.deepcopy(a)
            for idx in axis:
                axis_nums = [in_shape[idx] for in_shape in in_shapes]
                results[idx]=reduce(lambda x,y:x+y, axis_nums)
            return [results]
        if op == "topk":
            topk = self.attrs.get("topk", -1)
            assert len(in_shapes) == 1, f"topk ops only support in_shapes one tensor!"
            results = copy.deepcopy(a)
            results[-1] = results[-1] if topk==-1 else topk
            return [results, results] # value, idx
        if op in ["reduce","moe_reduce"]:
            attr_axis = self.attrs.get("axis", [])
            lens = len(a)
            axis = [ax+lens if ax < 0 else ax for ax in attr_axis]
            assert len(in_shapes) <= 2, f"{op} only support in_shapes less than two tensor!"
            if op == "moe_reduce":
                assert in_shapes[0][axis[0]] == in_shapes[1][-1], f"{op} only support in_shapes same topk!"
            results = []
            for idx, dim in enumerate(a):
                if idx in axis:
                    continue
                results.append(dim)
            return [results] # value, idx
        if op == "unsqueeze":
            attr_axis = self.attrs.get("axis", [])
            lens = len(a)
            axis = [ax+lens if ax < 0 else ax for ax in attr_axis]
            axis = sorted(axis,reverse=True)
            results = copy.deepcopy(a)
            for ax in axis:
                results.insert(ax, 1)
            return [results]
        if op == "squeeze":
            attr_axis = self.attrs.get("axis", [])
            lens = len(a)
            axis = [ax+lens if ax < 0 else ax for ax in attr_axis]
            results = []
            for idx, dim in enumerate(a):
                if idx in attr_axis and dim==1:
                    continue
                results.append(dim)
            return [results]
        if op == "expand":
            attr_axis = self.attrs.get("axis", [])
            values = self.attrs.get("values", [])
            assert len(attr_axis) == len(values), f"{op} only support the same length attr_axis: {attr_axis}, values: {values}!"
            lens = len(a)
            axis = [ax+lens if ax < 0 else ax for ax in attr_axis]
            results = copy.deepcopy(a)
            for idx, ax in enumerate(axis):
                results[ax] = values[idx]
            return [results]
            
        return [list(a)]
    
    def infer_memory(self, in_shapes: list[list[int]], in_dtypes: list[str],
                             out_shapes: list[list[int]], out_dtypes: list[str]) -> int:
        op = self.op_type
        if op in self.zero_memory_kernel:
            return 0
        else:
            return super().infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)
    
    def infer_flops(self, in_shapes, ctx=None):
            return 0
