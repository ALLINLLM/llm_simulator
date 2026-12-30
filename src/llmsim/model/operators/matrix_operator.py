"""GEMM 类算子：matmul/bmm（含量化、MoE group 变体）、attention 与 mHC 融合块。

口径约定：FLOPs = 2·M·K·N（MAC×2）；MoE 的 M 已由 Expand 或 Dispatch
给出，不再乘 TopK。访存量 = 读激活 +
读权重 + 写输出（quant 变体按 1B fp8 权重 / fp32 scale 逐项计）。"""
from __future__ import annotations
from functools import reduce
from math import prod

from .base_operator import OperatorSpec
from ..metadata.dtypes import DTYPE_BYTES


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
    
    
class GroupMatmulOperator(BmmOperator):
    """保留所有前导维。任务对决定 M，去重后命中的专家数决定 B 的读取量。"""
    kernel = 'group_matmul'
    weight_index = 1
    scale_index = None

    def _weight_shape(self, in_shapes):
        return in_shapes[self.weight_index] or self.attrs.get('weight_dims')

    def infer_flops(self, in_shapes, ctx=None):
        x = in_shapes[0]
        w = self._weight_shape(in_shapes)
        n = w[-2] if self.attrs.get('BT') else w[-1]
        m = self.attrs.get('effective_pairs', prod(x[:-1]))
        return 2.0 * m * x[-1] * n

    def infer_memory(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        """每个命中专家的本地权重和独立 Scale 各读一次；不改写张量容量。"""
        self._add_shape_dtype_info(in_shapes, in_dtypes, out_shapes, out_dtypes)
        w = self._weight_shape(in_shapes)
        slots = w[0] if len(w) == 3 else None
        active = self.attrs.get('active_experts')
        if active is None:
            active = slots  # 独立算子无路由统计时，保留全量读的兼容口径。
        if slots is not None and not 0 <= active <= slots:
            raise ValueError(f'active_experts={active} 超出本地专家槽位 {slots}')

        weight = other = 0.0
        for i, (shape, dtype) in enumerate(zip(in_shapes, in_dtypes, strict=True)):
            if i == self.weight_index:
                shape = w
            if not shape:
                continue
            unit = DTYPE_BYTES.get(dtype, 2.0)
            if i not in (self.weight_index, self.scale_index):
                other += prod(shape) * unit
                continue
            # 当前块量化 Scale 为 [E, blocks_K, blocks_N]；共享 Scale 不按专家缩放。
            axis = 0
            if i == self.scale_index:
                default_axis = 0 if len(shape) == 3 and shape[0] == slots else None
                axis = self.attrs.get('weight_scale_expert_axis', default_axis)
            if slots is not None and axis == 0:
                if shape[0] != slots:
                    raise ValueError('专家 Scale 与权重的槽位数不一致')
                weight += active * prod(shape[1:]) * unit
            else:
                weight += prod(shape) * unit
        self.weight_read_bytes = weight
        other += sum(prod(s) * DTYPE_BYTES.get(d, 2.0)
                     for s, d in zip(out_shapes, out_dtypes, strict=True) if s)
        return round(weight + other)


class QuantGroupMatmulOperator(GroupMatmulOperator):
    """输入顺序：x_quant、x_scale、weight_quant、weight_scale、topk_ids。"""
    kernel = 'quant_group_matmul'
    weight_index = 2
    scale_index = 3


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
        result = [[b, s, n * hd_v]]
        if 'lse_shape' in self.attrs:
            result.append(list(self.attrs['lse_shape']))
        return result

    def output_dtype(self, index):
        return 'fp32' if index == 1 and 'lse_shape' in self.attrs else super().output_dtype(index)

    def cache_indices(self):
        if self.attrs.get('cache_k_only'):
            return (1,)
        return tuple(self.kv_types) or (1, 2)

    @staticmethod
    def effective_context(length, *, window=None, ratio=None, topk=None):
        """单路缓存的实际参与长度：压缩和滑窗二选一，再取稀疏候选上限。"""
        length = max(0, length)
        if ratio and int(ratio) > 1:
            length //= int(ratio)
        elif window:
            length = min(length, int(window))
        return min(length, int(topk)) if topk else length

    def _kv_eff(self, kv: int, kv_type: str) -> int:
        return self.effective_context(kv, window=self.attrs.get('window') if kv_type == 'window' else None,
                                      ratio=self.attrs.get('ratio') if kv_type == 'ratio' else None,
                                      topk=self.attrs.get('index_topk'))

    def _heads(self) -> tuple[int, int]:
        """当前阶段本地 (q heads, kv heads)：优先 attrs，未声明则 MHA 回退 n_kv=n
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
            # 默认单 token decode；分块 prefill 的查询长度与累积 KV 长度不同。
            q, kv = int(ctx.get("query_len", 1)), int(ctx["kv_len"])
        else:
            # SGLang PCP 只缩短本地查询，已收集的 K 仍覆盖整个上下文。
            q = s
            kv = in_shapes[1][1] if len(in_shapes) > 1 and len(in_shapes[1]) >= 3 else s
        kv = self.effective_context(kv, window=self.attrs.get('window'), ratio=self.attrs.get('ratio'),
                                    topk=self.attrs.get('index_topk'))
        return 4.0 * b * q * kv * n * d

    def infer_memory(self, in_shapes: list[list[int]], in_dtypes: list[str],
                         out_shapes: list[list[int]], out_dtypes: list[str]) -> int:
        """访存量（R19）：读入+写出字节；kv_types 命中的输入按 kv_eff 裁剪。"""
        self._add_shape_dtype_info(in_shapes, in_dtypes, out_shapes, out_dtypes)
        in_shapes = [list(shape) for shape in in_shapes]
        if 'lse_shape' in self.attrs:
            out_shapes = out_shapes[:1]  # LSE 作为融合通信的附属载荷，不重复算 HBM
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

    def cache_indices(self):
        return tuple(self.kv_types) or (1,)

    def _index_length(self, in_shapes, kv_len=None):
        # V3.2 不声明 kv_types，默认只有 K；V4 声明的压缩 K 不应再累加原长度。
        return sum(self._kv_eff(kv_len or in_shapes[i][1], kind)
                   for i, kind in (self.kv_types or {1: 'full'}).items())

    def infer_shapes(self, in_shapes):
        return [[*in_shapes[0][:-1], self._index_length(in_shapes)]]

    def infer_flops(self, in_shapes, ctx=None):
        b, s = self._b_s(in_shapes)
        kv = self._index_length(in_shapes, (ctx or {}).get('kv_len'))
        return 2 * b * s * in_shapes[0][-1] * kv
    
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

