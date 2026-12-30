"""逐元素/路由类算子：norm、moe 路由、在线量化、激活、rope 与 io 杂项。

共性：无矩阵乘，按输出或输入元素数估算等效工作量；MoE 专家计算不在此处（由 group_matmul
承载），路由/查表类算子只搬运数据。"""
from __future__ import annotations
from functools import reduce
import copy
import math

from .base_operator import OperatorSpec
from .expert_load import ExpertLoad
from ..metadata.dtypes import DTYPE_BYTES


class NormOp(OperatorSpec):
    """逐元素等效工作量，输入已经是当前 SP/CP 分片。"""
    kernel = 'norm'

    def infer_shapes(self, in_shapes):
        return list(in_shapes[:len(self.outputs)])

    def infer_flops(self, in_shapes, ctx=None):
        return math.prod(in_shapes[0]) * (7 if self.op_type == 'layernorm' else 4)


class _RoutingOutput:
    def output_load(self, name, shape, step):
        """TopK 的本地任务；使用 EP 的层改由 Dispatch 产生负载。"""
        if name == self.attrs.get('expert_source') and self.attrs.get('num_experts'):
            return ExpertLoad.from_routing(self.attrs, shape[0] * shape[1])


class MoEOp(_RoutingOutput, OperatorSpec):
    """ops_dtype="moe" 归类类（hash_moe_router 等稀疏路由算子）。

    实际专家计算由 group_matmul/quant_group_matmul 承载；本类保持注册表
    "moe" 键与逐 op passthrough 语义。"""
    kernel: str = "moe"

    def infer_shapes(self, in_shapes):
        """路由 softmax+topk：输出 (topk_weights, topk_ids) 同形 [.., topk]。"""
        topk = self.attrs.get("topk", -1)
        # hash_moe_router 携带 tid2eid 查表：2-3 输入（routing[, input_ids[, tid2eid]]）
        assert len(in_shapes) in (2, 3), f"MoEOp ops only support in_shapes 2-3 tensor!"
        results = copy.deepcopy(in_shapes[0])
        results[-1] = results[-1] if topk==-1 else topk
        return [results, results] # value, idx

    def infer_flops(self, in_shapes, ctx=None):
        # 路由仅 softmax/topk/查表，量级远小于专家 GEMM，建模上忽略
        return 0


class QuantOp(OperatorSpec):
    """在线激活量化：x → (x_quant, x_scale)。

    fp8 权重层的 LinearLayer/MixtureOfExpertsLayer 在 quant matmul 前插入；
    scale 为 per-token 标量（[*x[:-1], 1]），每个激活元素按 3 次等效操作。"""
    kernel: str = "quant"

    def output_dtype(self, index):
        return 'fp32' if index else (self.attrs.get('quant_dtype') or 'fp8')

    def infer_shapes(self, in_shapes):
        a = list(in_shapes[0])
        # group_wise = 量化 block 大小（如 128）→ scale 按 K/block 分组；
        # 缺省（未绑定 block）→ per-token 标量 scale
        group_wise = self.attrs.get("group_wise")
        scale_shape = a[-1] // int(group_wise) if group_wise else 1
        return [list(a), [*a[:-1], scale_shape]]

    def infer_flops(self, in_shapes, ctx=None):
        return 3 * math.prod(in_shapes[0])


class ActivationOp(OperatorSpec):
    """gelu/attn_sink…：原样；silu_mul：末维减半；residual_add：取输入 1。"""
    kernel: str = "activation"
    def infer_shapes(self, in_shapes):
        """按激活类型推导输出形状。"""
        if self.op_type == "silu_mul":
            a = in_shapes[0]
            result = copy.deepcopy(a)
            result[-1] = result[-1]//2
            return [result]
        if self.op_type == "residual_add":
            return [list(in_shapes[1])]
        return [list(in_shapes[0])]

    def infer_flops(self, in_shapes, ctx=None):
        per_element = {'silu_mul': 5, 'gelu': 8, 'residual_add': 1}.get(self.op_type, 0)
        return per_element * math.prod(self.infer_shapes(in_shapes)[0])


class RotaryEmbeddingOp(OperatorSpec):
    kernel: str = "rope"
    """rotary"""
    # 注：docstring 跟在 kernel 赋值后为普通字符串而非真实 docstring，保持原样不动
    def infer_shapes(self, in_shapes):
        """rope 恒为多输入（q/k[/cos/sin]…）：跳过 inputs[0] 的 hidden 状态，
        只对 q/k 各输出逐一套用形状。"""
        return list(in_shapes[1:len(self.outputs)+1])

    def infer_flops(self, in_shapes, ctx=None):
        return 3 * sum(math.prod(shape) for shape in self.infer_shapes(in_shapes))

    def infer_memory(self, in_shapes: list[list[int]], in_dtypes: list[str],
                         out_shapes: list[list[int]], out_dtypes: list[str]) -> int:
        """访存量（R19）：读入+写出字节；带权重的子类并入 attrs weight_dims×weight_dtype。

        rope 特例：读侧只计 q/k/cos-sin（inputs[:3]），另并入旋转表权重
        （b·s × head_dim，rope 表随序列长度增长）。"""
        super().infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)
        total = 0.0
        # 普通 RoPE 有 Q/K，索引器仅有 Q；旋转表均为最后一个输入。
        for shp, dt in zip(in_shapes[:-1], in_dtypes[:-1]):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        # weight
        b, s = in_shapes[1][:2]
        total += b * s * in_shapes[-1][-1] * DTYPE_BYTES.get(in_dtypes[-1], 2.0)
        for shp, dt in zip(out_shapes, out_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        return int(total)


class IoOp(_RoutingOutput, OperatorSpec):
    """embedding/compressor/indexer/hc 等：逐 op_type 固定形状，缺省原样。"""
    kernel: str = "io"
    context_layouts = ('context_shard', 'context_hidden_layout',
                       'ffn_input_layout', 'ffn_output_layout')
    zero_memory_kernel = [
        *context_layouts, 'context_payload', 'context_kv_layout', 'context_topk_merge',
        "split", "reshape", "transpose", "unsqueeze", "squeeze", "expand",
        "attention_input_layout", "attention_output_layout", "sp_residual_layout",
    ]
    def infer_shapes(self, in_shapes):
        """逐 op_type 推形状：embedding 查表、split 按比例切、reshape 支持 -1
        自适应维、concat 沿轴求和；未覆盖的 op_type 原样透传首输入。"""
        a = in_shapes[0]
        b, s = self._b_s(in_shapes)
        op = self.op_type
        if op == 'context_payload':
            return [list(self.attrs['payload_shape'])]
        if op == 'context_kv_layout':
            kv_length = self.attrs['kv_length']
            value_shape = self.attrs.get('value_shape')
            shapes = []
            for index in range(len(self.outputs)):
                if index < len(in_shapes):
                    tail = in_shapes[index][2:]
                    batch = in_shapes[index][0]
                elif index == 1 and value_shape:
                    batch, _, *tail = value_shape
                else:
                    batch, *tail = in_shapes[0]
                    tail = tail[1:]
                shapes.append([batch, kv_length, *tail])
            return shapes
        if op == 'context_topk_merge':
            return list(in_shapes[:len(self.outputs)])
        if op in self.context_layouts:
            length = in_shapes[-1][1]  # 参照张量提供真实长度，不能将 padding 算作有效 KV
            return [[t[0], length, *t[2:]] for t in in_shapes[:-1]]
        if op == 'sp_residual_layout':
            # 残差在本地区间和区间外分别以分片、逻辑全长视图表示，不额外搬运。
            return [[*self.attrs['token_shape'], *a[2:]]]
        if op == 'attention_input_layout':
            return [[b, s, a[-1] * self.attrs['head_factor']]]
        if op == 'attention_output_layout':
            return [[b, s, a[-1] // self.attrs['head_factor']]]
        if op == "embedding":
            # embedding 查表：词表张量在 inputs[1]，输出仅按 (b, s) 展开到 hidden
            hidden = in_shapes[1][-1]
            return [[b, s, hidden]]
        if op == "index_array":
            # 按索引数组重排：不搬数据，仅将 attrs 指定轴替换为索引表长度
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
            # 按比例切分（qkv 按 2:1:1 之类）：各份取 floor(axis*r/sum)，
            # 建模口径不做余数补偿，总元数可能差 1-2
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
                # update dim
                assert len(sub_axis) == 1 or len(sub_shape) == 1 and (-1 not in sub_axis), f"sub_axis:{sub_axis} and sub_shape:{sub_shape} set error, not support two inputs more than 2 dims and sub_axis existing -1, please set again!"
                if sub_shape.count(-1)==1:
                    # -1 自适应维：先合并原轴积，再整除回推目标维
                    ori_dim = results[sub_axis[0]] if len(sub_axis) == 1 else reduce(lambda x,y:results[x]*results[y], sub_axis)
                    reduce_sub_shape = reduce(lambda x,y:x*y, sub_shape)
                    indice = list(sub_shape).index(-1)
                    sub_shape[indice] = math.ceil(ori_dim/(-reduce_sub_shape))
                    
                elif -1 in sub_shape:
                    raise RuntimeError(f"sub_shape:{sub_shape} -1 dim must less than 2")
                    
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
        if op in ("topk", "indexer_topk"):
            topk = self.attrs.get("topk", -1)
            assert len(in_shapes) == 1, f"topk ops only support in_shapes one tensor!"
            results = copy.deepcopy(a)
            results[-1] = results[-1] if topk==-1 else topk
            return [results, results] # value, idx
        if op == "hash_moe_router":
            # token-id 查表路由（tid2eid）：输出同 topk——(topk_weights, topk_ids)
            # token-id 查表路由：输出 (topk_weights, topk_ids) 同形 [.., topk]
            topk = self.attrs.get("num_experts_per_tok", -1)
            results = copy.deepcopy(a)
            if results and results[-1] and topk != -1:
                results[-1] = topk
            return [results, results]
        if op == "csum":
            # 压缩 token 的累积位置索引：seq 维按压缩率收缩
            ratio = int(self.attrs.get("ratio") or 1)
            results = copy.deepcopy(a)
            if len(results) > 1 and results[1]:
                results[1] = max(1, int(results[1]) // ratio)
            return [results]
        if op in ["reduce","moe_reduce"]:
            # moe_reduce：沿 topk 轴加权归约专家输出，被归约轴消失；
            # 校验 inputs[1]（topk_ids）末维 = inputs[0] 归约轴长度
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
            # 插入位置语义：-1 → 末尾（len），-2 → len-1 …（比 reshape/expand 多 +1）
            axis = [ax+lens+1 if ax < 0 else ax for ax in attr_axis]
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
        """视图类算子（zero_memory_kernel）零访存：reshape/transpose 等只是
        元数据变换，实际不搬数据。"""
        op = self.op_type
        if op == 'embedding':
            # 只读取本次查表行，而不是扫描全部词表；读表和写回精度可不同。
            self._add_shape_dtype_info(in_shapes, in_dtypes, out_shapes, out_dtypes)
            ids = math.prod(in_shapes[0]) * DTYPE_BYTES[in_dtypes[0]]
            return int(ids + math.prod(out_shapes[0]) * (DTYPE_BYTES[in_dtypes[1]] + DTYPE_BYTES[out_dtypes[0]]))
        if op in self.zero_memory_kernel:
            return 0
        else:
            return super().infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)
    
    def infer_flops(self, in_shapes, ctx=None):
        return 5 * math.prod(in_shapes[0]) if self.op_type == 'softmax' else 0
