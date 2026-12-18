"""GEMM 类算子：matmul/bmm（含量化、MoE group 变体）、attention 与 mHC 融合块。

口径约定：FLOPs = 2·M·K·N（MAC×2）；M 对 MoE gateup 额外乘 TOPK（每 token
选 TOPK 专家），down_proj 的 M 已含 topk 维不再重复乘。访存量 = 读激活 +
读权重 + 写输出（quant 变体按 1B fp8 权重 / fp32 scale 逐项计）。"""
from __future__ import annotations
from functools import reduce

from .base_operator import OperatorSpec
from ...comm.quant import DTYPE_BYTES


class BmmOperator(OperatorSpec):
    """batched matmul：输出 [*A[:-1], B[-1]]；B 优先取 attrs["weight_dims"]
    （spec 权威口径；MoE 的 inputs[1] 是 routing 辅助张量而非 matmul 操作数）。"""
    kernel: str = "bmm"
    def _weight_shape(self, in_shapes):
        # 权重形状以 attrs["weight_dims"] 为权威（spec 口径），inputs[1] 仅为运行时备选
        return in_shapes[1] or self.attrs.get("weight_dims")

    def infer_shapes(self, in_shapes):
        """输出 [*A[:-1], N]；BT=True 表示权重以 (N,K) 转置布局存储（如
        qkv 拆分场景），此时 K/N 取 B[-1]/B[-2] 对调。"""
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
    """稠密 matmul（qkv_proj/o_proj/lm_head 等）：FLOPs 与 bmm 同式，
    attrs["topk"]>1 时按每 token 复制 topk 份输入（如 mtp/lm_head 投机展开）。"""
    kernel: str = "matmul"

    def infer_flops(self, in_shapes, ctx=None):
        f = super().infer_flops(in_shapes, ctx)
        return f * int(self.attrs.get("topk") or 1)


class QuantMatmulOperator(MatmulOperator):
    """量化 matmul：inputs = (x_quant, x_scale, weight_quant, weight_scale)。

    形状/FLOPs 与 matmul 一致（B 取 inputs[2] 的量化权重）；访存按各输入
    dtype（x_quant/weight 为 1B 的 fp8，scale 为 fp32）逐项读入。"""
    kernel: str = "quant_matmul"

    def _weight_shape(self, in_shapes):
        return in_shapes[2] or self.attrs.get("weight_dims")
    
    
class GroupMatmulOperator(MatmulOperator):
    """MoE 专家分组 GEMM：inputs[-1] 为 topk_ids，其末维即 TOPK。

    gateup 阶段每 token 经 TOPK 专家 → 输出 [.., TOPK, N]；down 阶段
    输入已带 TOPK 维 → 输出 [.., N]。"""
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
        """gateup：2·M·K·N×TOPK（每 token 选 TOPK 专家）；down：M 已含 topk
        维、不重复乘（也不吃 attrs["topk"]，避免与 ids 末维双计）。"""
        TOPK = int(in_shapes[-1][-1] or 1)
        f = BmmOperator.infer_flops(self, in_shapes, ctx)
        A = in_shapes[0]
        if len(A) == 4 and A[-2] == TOPK:
            # moe down：M 已含 topk
            return f
        # moe gateup
        return f * TOPK


class QuantGroupMatmulOperator(GroupMatmulOperator):
    """MoE 量化 group matmul：inputs = (x_quant, x_scale, weight_quant,
    weight_scale, topk_ids)；weight 取 inputs[2]，topk_ids 恒为末位输入。"""
    kernel: str = "quant_group_matmul"

    def _weight_shape(self, in_shapes):
        return in_shapes[2] or self.attrs.get("weight_dims")


class AttentionOp(OperatorSpec):
    """fused attention：flops = 4·b·q·kv_eff·n·(d + d_v)。

    d/d_v 优先取 attrs（head_dim / v_head_dim，infer-in-class），缺省回退
    输入 shape；kv_eff 由 attrs 裁剪：window（V4 sliding）→ ratio（V4 压缩）
    → index_topk（V32/V4 csa）。sdpa/sliding（独立 v）由 AttentionLayer 注入
    v_head_dim；MLA/sparse（吸收态）无 v 项。"""
    kernel: str = "attention"

    def __init__(self, name: str, ops_dtype: str, inputs: list[str] | None = None,
                     outputs: list[str] | None = None, attrs: dict[str, Any] | None = None,
                     layer: str | None = None, certainty: str = "template"):
        super().__init__(
            name,
            ops_dtype,
            inputs,
            outputs,
            attrs,
            layer,
            certainty
        )
        # window/ratio/topk 惰性读取（mla_attrs 在构造后才 update 进 attrs）
        self.kv_types = self.attrs.get("kv_types", {}) or {}

    def infer_shapes(self, in_shapes):
        """输出 [b, s, n·hd_v]：hd_v 优先从独立 v 张量（inputs[2]）反推，
        否则取 attrs（sdpa/sliding 有独立 v；MLA 吸收态 v_head_dim=head_dim）。"""
        b, s = self._b_s(in_shapes)
        n = self.attrs.get("num_heads") or 1
        n_kv = self.attrs.get("num_kv_heads") or n
        if len(in_shapes) >= 3 and in_shapes[2]:
            hd_v = in_shapes[2][-1] // n_kv
        else:
            hd_v = (self.attrs.get("v_head_dim") or self.attrs.get("head_dim") or 0)
        return [[b, s, n * hd_v]]

    def _kv_eff(self, kv: int, kv_type: str) -> int:
        """物理 kv_len → 单输入有效上下文：window 取滑窗截断、ratio 取压缩
        层折叠后的长度、index_topk 再截为稀疏检索命中数——可叠加生效。"""
        window = self.attrs.get("window")
        ratio = self.attrs.get("ratio")
        topk = self.attrs.get("index_topk")
        if kv_type == "window" and window:
            kv = min(kv, int(window))
        elif kv_type == "ratio" and ratio:
            kv = kv // int(ratio)
        if topk:
            kv = min(kv, int(topk))
        return kv

    def _heads(self) -> tuple[int, int]:
        """模型级 (q heads, kv heads)：优先 attrs，未声明则 MHA 回退 n_kv=n
        （GQA 只在 attrs 显式给出 num_kv_heads 时才成立）。"""
        n = int(self.attrs.get("num_heads") or self.attrs.get("num_heads_per_card") or 0)
        n_kv = int(self.attrs.get("num_kv_heads") or n or 1)
        return n, n_kv

    def infer_flops(self, in_shapes, ctx=None):
        """FLOPs = 4·b·q·kv_eff·n·d：QK^T 与 PV 各 2·q·kv·d（×2 MAC→FLOP）；
        MLA/sparse 吸收态无独立 v_head_dim 项（d_v=d）。decode 时 q=1、
        kv 取 ctx["kv_len"]。"""
        b, s = self._b_s(in_shapes)
        n, n_kv = self._heads()
        d = int(self.attrs.get("head_dim") or 0)
        if not d and in_shapes and in_shapes[0]:
            d = int(in_shapes[0][-1]) // max(n, 1)
        if ctx and ctx.get("kv_len"):
            q, kv = 1, int(ctx["kv_len"])
        else:
            q = kv = s
        # 有效上下文链（infer-in-class，对齐 V4 各 lt 语义）：
        # 压缩层 ratio 先行 → index_topk 截断；sliding（ratio<=1）用 window
        window = self.attrs.get("window")
        ratio = self.attrs.get("ratio")
        topk = self.attrs.get("index_topk")
        if ratio:
            kv = kv // int(ratio)
        if topk:
            kv = min(kv, int(topk))
        if not ratio or int(ratio) <= 1:
            if window:
                kv = min(kv, int(window))
        return 4.0 * b * q * kv * n * d

    def infer_memory(self, in_shapes: list[list[int]], in_dtypes: list[str],
                         out_shapes: list[list[int]], out_dtypes: list[str]) -> int:
        """访存量（R19）：读入+写出字节；kv_types 命中的输入按 kv_eff 裁剪。"""
        self._add_shape_dtype_info(in_shapes, in_dtypes, out_shapes, out_dtypes)
        total = 0.0
        for kv_idx, kv_type in (self.attrs.get("kv_types") or {}).items():
            if kv_idx < len(in_shapes) and in_shapes[kv_idx]:
                in_shapes[kv_idx][1] = self._kv_eff(in_shapes[kv_idx][1], kv_type)
        for shp, dt in zip(in_shapes, in_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        for shp, dt in zip(out_shapes, out_dtypes):
            if shp:
                total += reduce(lambda x, y: x * y, shp) * DTYPE_BYTES.get(dt, 2.0)
        return int(total)


class MqaLogitsOperator(AttentionOp):
    """MQA logits 双算子（索引器打分）：单共享 KV 对 q 逐 head 算内积，
    输出 logits 沿 kv 维拼接各 kv_types 输入的有效长度。"""
    kernel: str = "mqa_logists"

    def infer_shapes(self, in_shapes):
        A = in_shapes[0]
        kv = in_shapes[1][1]
        for kv_idx, kv_type in self.kv_types.items():
            kv += self._kv_eff(in_shapes[kv_idx][1], kv_type)
        assert len(A) == 3, f"A shape ndim is 3 : {A}"
        return [[*A[:-1], kv]]

    def infer_flops(self, in_shapes, ctx=None):
        b, s = self._b_s(in_shapes)
        hd = in_shapes[0][-1]
        n =  self.attrs.get("num_heads")
        d = hd//n
        # FLOPs 用模型级 head 数（未按 tp 切分），compute_flops_graph 内部 ÷tp；
        # 与 shape 的 num_heads_per_card 解耦，避免二次除 tp。

        # 首行赋值恒被下一行覆盖，保留原状
        kv = in_shapes[1][1]
        kv = 0
        for kv_idx, kv_type in self.kv_types.items():
            kv += self._kv_eff(in_shapes[kv_idx][1], kv_type)
        return 2 * b * n * (s * kv * d)
    
class MHCPreOperator(BmmOperator):
    kernel: str = "mhc_pre"
    
    def infer_shapes(self, in_shapes):
        """
        Forward pass for mHC pre block.

        Args:
            residual: shape (..., hc_mult, hidden_size), dtype torch.bfloat16
            fn: shape (hc_mult3, hc_mult * hidden_size), dtype torch.float32
            hc_scale: shape (3,), dtype torch.float32
            hc_base: shape (hc_mult3,), dtype torch.float32
            rms_eps: RMS normalization epsilon
            hc_pre_eps: pre-mix epsilon
            hc_sinkhorn_eps: sinkhorn epsilon
            hc_post_mult_value: post-mix multiplier value
            sinkhorn_repeat: number of sinkhorn iterations
            n_splits: split-k factor;

        Returns:
            post_mix: shape (..., hc_mult, 1), dtype torch.float32
            comb_mix: shape (..., hc_mult, hc_mult), dtype torch.float32
            layer_input: shape (..., hidden_size), dtype torch.bfloat16
        """
        residual = in_shapes[0]
        fn = in_shapes[1]
        hc_mult = self.attrs.get("hc_mult", 1)
        hidden_size = self.attrs.get("hidden_size", 1)
        assert len(residual) == 4, f"MHCPreOperator residual shape only support ndim=4, actually residual:{residual} !"
        assert fn[-1] == hc_mult*hidden_size, f"MHCPreOperator fn last dim must be hc_mult*hidden_size !"
        post_mix = [*residual[:-2], hc_mult, 1]
        comb_mix = [*residual[:-2], hc_mult, hc_mult]
        layer_input = [*residual[:-2], hidden_size]
        return [post_mix, comb_mix, layer_input]

    def infer_flops(self, in_shapes, ctx=None):
        residual = in_shapes[0]
        fn = in_shapes[1]
        return reduce(lambda x,y:x*y, residual[:-2]) * reduce(lambda x,y:x*y, fn) * 2
    
class HCHeadOperator(MHCPreOperator):
    kernel: str = "hc_head"
    def infer_shapes(self, in_shapes):
            """
            Forward pass for mHC pre block.
    
            Args:
                residual: shape (..., hc_mult, hidden_size), dtype torch.bfloat16
                fn: shape (hc_mult3, hc_mult * hidden_size), dtype torch.float32
                hc_scale: shape (3,), dtype torch.float32
                hc_base: shape (hc_mult3,), dtype torch.float32
                rms_eps: RMS normalization epsilon
                hc_pre_eps: pre-mix epsilon
    
            Returns:
                layer_input: shape (..., hidden_size), dtype torch.bfloat16
            """
            residual = in_shapes[0]
            hidden_size = self.attrs.get("hidden_size", 1)
            layer_input = [*residual[:-2], hidden_size]
            return [layer_input]
    
class MHCPostOperator(BmmOperator):
    kernel: str = "mhc_post"
    
    def infer_shapes(self, in_shapes):
        """
        Forward pass for mHC pre block.

        Args:
            layer_input: shape (..., hidden_size), dtype torch.bfloat16
            residual: shape (..., hc_mult, hidden_size), dtype torch.bfloat16
            post_mix: shape (..., hc_mult, 1), dtype torch.float32
            comb_mix: shape (..., hc_mult, hc_mult), dtype torch.float32
        Returns:
            mhc_x: shape (..., hc_mult, hidden_size), dtype torch.bfloat16
        """
        residual = in_shapes[1]
        return [residual]

    def infer_flops(self, in_shapes, ctx=None):
        residual = in_shapes[1]
        comb_mix = in_shapes[3]
        return reduce(lambda x,y:x*y, residual) * comb_mix[-2] * 2

