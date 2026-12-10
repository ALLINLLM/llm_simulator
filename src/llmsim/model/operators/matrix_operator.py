from __future__ import annotations
from functools import reduce

from .base_operator import OperatorSpec
from ...comm.quant import DTYPE_BYTES


class BmmOperator(OperatorSpec):
    """batched matmul：输出 [*A[:-1], B[-1]]；B 优先取 attrs["weight_dims"]
    （spec 权威口径；MoE 的 inputs[1] 是 routing 辅助张量而非 matmul 操作数）。"""
    kernel: str = "bmm"
    def _weight_shape(self, in_shapes):
        return in_shapes[1] or self.attrs.get("weight_dims")

    def infer_shapes(self, in_shapes):
        BT = self.attrs.get("BT", False)
        A = in_shapes[0]
        B = self._weight_shape(in_shapes)
        K, N = B[-2], B[-1]
        if BT:
            N, K = B[-2], B[-1]
        assert A[-1] == K, f"A and B shape is in valid：{in_shapes}"
        return [[*A[:-1], N]]

    def infer_flops(self, in_shapes, ctx=None):
        BT = self.attrs.get("BT", False)
        A = in_shapes[0]
        B = self._weight_shape(in_shapes)
        N = B[-1]
        if BT:
            N = B[-2]
        M = reduce(lambda x, y: x * y, A[:-1])
        return 2.0 * M * A[-1] * N


class MatmulOperator(BmmOperator):
    kernel: str = "matmul"

    def infer_flops(self, in_shapes, ctx=None):
        f = super().infer_flops(in_shapes, ctx)
        return f * int(self.attrs.get("topk") or 1)
    
    
class GroupMatmulOperator(MatmulOperator):
    kernel: str = "group_matmul"
    
    def infer_shapes(self, in_shapes):
        BT = self.attrs.get("BT", False)
        A = in_shapes[0]
        B = self._weight_shape(in_shapes)
        K, N = B[-2], B[-1]
        if BT:
            N, K = B[-2], B[-1]
        TOPK = in_shapes[-1][-1]
        assert A[-1] == K, f"A and B shape is in valid：{in_shapes}"
        if len(A) == 4 and A[-2] == TOPK:
            # moe down
            return [[*A[:-1], N]]
        else:
            # moe gateup
            return [[*A[:-1], TOPK, N]]

    def infer_flops(self, in_shapes, ctx=None):
        TOPK = in_shapes[-1][-1]
        f = super().infer_flops(in_shapes, ctx)
        A = in_shapes[0]
        if len(A) == 4 and A[-2] == TOPK:
            # moe down
            return f * TOPK
        else:
            # moe gateup
            return f


class AttentionOp(OperatorSpec):
    """fused attention：in[0]=[b, s, ...]，out=[b, s, n_pc*hd]；
    flops=4·n_pc·d_h·(q·kv_eff)。kv_eff 由 attrs 裁剪（infer-in-class）：
    window（V4 sliding）→ ratio（V4 压缩）→ index_topk（V32/V4 csa）。"""
    kernel: str = "attention"
    def infer_shapes(self, in_shapes):
        b, s = self._b_s(in_shapes)
        n =  self.attrs.get("num_heads")
        n_kv =  self.attrs.get("num_kv_heads")
        hd_v = in_shapes[2][-1] // n_kv # last n_kv*v_dim // n_kv
        return [[b, s, n * hd_v]]

    def _kv_eff(self, kv: int) -> int:
        window = self.attrs.get("window")
        if window:
            kv = min(kv, int(window))
        ratio = self.attrs.get("ratio")
        if ratio:
            kv = kv // int(ratio)
        topk = self.attrs.get("index_topk")
        if topk:
            kv = min(kv, int(topk))
        return kv

    def infer_flops(self, in_shapes, ctx=None):
        b, s = self._b_s(in_shapes)
        hd = in_shapes[0][-1]
        hd_v = in_shapes[2][-1]
        n =  self.attrs.get("num_heads")
        n_kv =  self.attrs.get("num_kv_heads")
        d = hd//n
        d_v = hd_v//n_kv
        # FLOPs 用模型级 head 数（未按 tp 切分），compute_flops_graph 内部 ÷tp；
        # 与 shape 的 num_heads_per_card 解耦，避免二次除 tp。
        
        kv = in_shapes[1][1]
        kv = self._kv_eff(kv)
        return 2 * b * n * (s * kv * d + s * kv * d_v)
    
    def infer_memory(self, in_shapes: list[list[int]], in_dtypes: list[str],
                         out_shapes: list[list[int]], out_dtypes: list[str]) -> int:
        """访存量（R19）：读入+写出字节；带权重的子类并入 attrs weight_dims×weight_dtype。"""
        self._add_shape_dtype_info(in_shapes, in_dtypes, out_shapes, out_dtypes)
        total = 0.0
        # dupate k，v的kv lens：slide， compress
        in_shapes[1][1] = self._kv_eff(in_shapes[1][1])
        in_shapes[2][1] = self._kv_eff(in_shapes[2][1])
        for shp, dt in zip(in_shapes, in_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        for shp, dt in zip(out_shapes, out_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        return int(total)


class MqaLogitsOperator(AttentionOp):
    kernel: str = "mqa_logists"
    
    def infer_shapes(self, in_shapes):
        A = in_shapes[0]
        kv = in_shapes[1][1]
        kv = self._kv_eff(kv)
        assert len(A) == 3, f"A shape ndim is 3 : {A}"
        return [[*A[:-1], kv]]

    def infer_flops(self, in_shapes, ctx=None):
        b, s = self._b_s(in_shapes)
        hd = in_shapes[0][-1]
        n =  self.attrs.get("num_heads")
        d = hd//n
        # FLOPs 用模型级 head 数（未按 tp 切分），compute_flops_graph 内部 ÷tp；
        # 与 shape 的 num_heads_per_card 解耦，避免二次除 tp。
        
        kv = in_shapes[1][1]
        kv = self._kv_eff(kv)
        return 2 * b * n * (s * kv * d)

