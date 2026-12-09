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

    def infer_memory(self, in_shapes, in_dtypes, out_shapes, out_dtypes) -> int:
        total = super().infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)
        wdims = self.attrs.get("weight_dims")
        if wdims:
            n = 1
            for d in wdims:
                n *= int(d)
            total += int(n * DTYPE_BYTES.get(self.attrs.get("weight_dtype") or "bf16", 2.0))
        return int(total)
    
    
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
            

    def infer_memory(self, in_shapes, in_dtypes, out_shapes, out_dtypes) -> int:
        total = super().infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)
        wdims = self.attrs.get("weight_dims")
        if wdims:
            n = 1
            for d in wdims:
                n *= int(d)
            total += int(n * DTYPE_BYTES.get(self.attrs.get("weight_dtype") or "bf16", 2.0))
        return int(total)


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
        d = int(self.attrs.get("head_dim") or 0)
        # FLOPs 用模型级 head 数（未按 tp 切分），compute_flops_graph 内部 ÷tp；
        # 与 shape 的 num_heads_per_card 解耦，避免二次除 tp。
        if self.attrs.get("num_heads"):
            n_pc = int(self.attrs["num_heads"])
        else:
            n_pc = int(self.attrs.get("num_heads_per_card") or 0)
        if ctx and ctx.get("kv_len"):
            q, kv = 1, int(ctx["kv_len"])
        else:
            q, kv = s, s
        kv = self._kv_eff(kv)
        return 4.0 * b * q * kv * n_pc * d

