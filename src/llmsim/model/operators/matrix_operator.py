from __future__ import annotations
from functools import reduce

from .base_operator import OperatorSpec
from ...comm.quant import DTYPE_BYTES


class BmmOperator(OperatorSpec):
    """batched matmul：输出 [*A[:-1], B[-1]]；B 优先取 attrs["weight_dims"]
    （spec 权威口径；MoE 的 inputs[1] 是 routing 辅助张量而非 matmul 操作数）。"""
    kernel: str = "bmm"
    def _weight_shape(self, in_shapes):
        return self.attrs.get("weight_dims") or in_shapes[1]

    def infer_shapes(self, in_shapes):
        op = self.op_type
        if op == "mla_q_b":
            # 融合 MLA（旧 8f58549 语义）：输出按每卡 head 数展开
            nope = int(self.attrs.get("nope") or 0)
            rope = int(self.attrs.get("rope") or 0)
            n_pc = int(self.attrs.get("heads_per_card") or 0)
            b, s = self._b_s(in_shapes)
            return [[b, s, n_pc * (nope + rope)]]
        if op == "mla_kv_b":
            # 双输出（k/v 各 nope/v_dim 宽，[b, n, s, d] 布局）
            nope = int(self.attrs.get("nope") or 0)
            vdim = int(self.attrs.get("v_dim") or 0)
            wd = self.attrs.get("weight_dims") or []
            n = 0
            if wd and nope + vdim:
                n = int(wd[0]) // (nope + vdim)
            n = n or int(self.attrs.get("heads_per_card") or 0)
            b, s = self._b_s(in_shapes)
            return [[b, n, s, nope], [b, n, s, vdim]]
        BT = self.attrs.get("BT", False)
        A = in_shapes[0]
        B = self._weight_shape(in_shapes)
        K, N = B[-2], B[-1]
        if BT:
            N, K = B[-2], B[-1]
        if op == "mla_o_proj" and A[-1] != K:
            # 融合 MLA：attn 输出为 qk 宽度（nope+rope），o_proj 权重 in 维为
            # v 宽度——语义上由 MLA 核内部吸收，形状校验跳过（旧规则无 assert）。
            return [[*A[:-1], N]]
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


class AttentionOp(OperatorSpec):
    """fused attention：in[0]=[b, s, ...]，out=[b, s, n_pc*hd]；
    flops=4·n_pc·d_h·(q·kv_eff)。kv_eff 由 attrs 裁剪（infer-in-class）：
    window（V4 sliding）→ ratio（V4 压缩）→ index_topk（V32/V4 csa）。"""
    kernel: str = "attention"
    def infer_shapes(self, in_shapes):
        b, s = self._b_s(in_shapes)
        hd = int(self.attrs.get("head_dim") or 0)
        n = int(self.attrs.get("num_heads") or 0) or int(self.attrs.get("num_heads_per_card") or 1)
        return [[b, s, n * hd]]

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


class MoEOp(OperatorSpec):
    """moe_router/hash_moe_router：out=[b,s,n_exp]；moe_experts：out=[b,s,hidden_out]。
    flops=2·tok·n_topk·(3·h·i)。"""
    kernel: str = "moe"
    def infer_shapes(self, in_shapes):
        b, s = self._b_s(in_shapes)
        if self.op_type in ("moe_router", "hash_moe_router"):
            n_exp = int(self.attrs.get("num_experts")
                        or self.attrs.get("num_experts_per_card") or 0)
            return [[b, s, n_exp]]
        if self.op_type == "moe_experts":
            hidden_out = int(self.attrs.get("hidden_out") or in_shapes[0][-1])
            return [[b, s, hidden_out]]
        return [list(in_shapes[0])]

    def infer_flops(self, in_shapes, ctx=None):
        b, s, h = in_shapes[0]
        toks = b * (ctx.get("tokens", s) if ctx else s)
        topk = int(self.attrs.get("num_experts_per_tok") or 1)
        i = int(self.attrs.get("intermediate") or 0)
        return 2.0 * toks * topk * 3 * h * i

