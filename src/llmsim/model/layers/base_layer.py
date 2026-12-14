from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from functools import reduce
from abc import ABC, abstractmethod
from ..operators import OperatorSpec, create_operator
from ...comm.quant import DTYPE_BYTES, _BLOCKED_DTYPES
from ..registry import _layer_registry, register_layer
from ..metadata import ModelMeta, resolve_component_dtype


@dataclass
class WeightSpec:
    name: str
    dims: list[int]
    dtype: str = "bf16"
    params: int = 0
    scale_type: str = "per_channel"
    kind: str = ""                # 规范组件名（embed/layers/mla/...）；空则由 kernel 推导
    active_params: int | None = None   # None → 恒等于 params
    buffer: bool = False          # True → 非参数张量（如 rope 表），不进 weight_stats
    scale_dims: list[int] | None = None   # R25：块量化 scale 形状（随 weight 管理）
    scale_dtype: str | None = None        # R25：scale 张量 dtype（ue8m0→fp8，否则 fp32）
    quant_block: list[int] | None = None

    @property
    def flat_params(self) -> int:
        if self.params:
            return self.params
        n = 1
        for d in self.dims:
            n *= int(d)
        return n

    def bytes(self) -> float:
        return self.flat_params * DTYPE_BYTES.get(self.dtype, 2.0)

    def bind_scale(self, quant) -> None:
        """R25：块量化权重绑定 scale 形状/dtype（幂等；非块量化 dtype 无操作）。

        scale 形状 = [*dims[:-2], ceil(d[-2]/b0), ceil(d[-1]/b1)]。"""
        import math
        if not getattr(quant, "block", None) or self.dtype not in _BLOCKED_DTYPES:
            return
        if len(self.dims) < 2:
            return
        b0, b1 = quant.block
        self.quant_block = quant.block
        self.scale_dims = [*self.dims[:-2],
                           math.ceil(self.dims[-2] / b0), math.ceil(self.dims[-1] / b1)]
        self.scale_dtype = "fp8" if quant.scale_bytes == 1.0 else "fp32"


@dataclass
class ParallelSpec:
    mode: str = "none"                     # column | row | kv_heads | experts | none
    axis: int = 0
    out_per_card: int | None = None
    num_heads_per_card: int | None = None
    num_kv_heads_per_card: int | None = None
    reduce: str = "allreduce"


@dataclass
class LayerSpec:
    name: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    attrs_extra: dict = field(default_factory=dict)
    kernel: str = ""                       # 展开 kernel op_type（空=多个 kernel 需覆盖 op_specs
    weight: list[WeightSpec]| WeightSpec | None = None
    
    def __post_init__(self):
        if self.weight is None:
            return
        elif isinstance(self.weight, WeightSpec):
            self.inputs.append(self.weight.name)
        else:
            self.inputs.extend([w.name for w in self.weight if isinstance(w, WeightSpec)])

    def op_specs(self) -> list[OperatorSpec]:
        if not self.kernel:
            raise NotImplementedError(f"op_specs() not implemented for {type(self).__name__}")
        if not self.attrs_extra.get("op_type") and self.kernel:
            self.attrs_extra["op_type"] = self.kernel
        attrs = {"tp": self.parallel.mode, **self.attrs_extra}
        if self.parallel.out_per_card is not None:
            attrs["out_dim_per_card"] = self.parallel.out_per_card
        if self.parallel.num_heads_per_card is not None:
            attrs["num_heads_per_card"] = self.parallel.num_heads_per_card
        if self.parallel.num_kv_heads_per_card is not None:
            attrs["num_kv_heads_per_card"] = self.parallel.num_kv_heads_per_card
        return [create_operator(self.name, self.ops_dtype,
                                list(self.inputs), list(self.outputs), attrs)]

    @property
    def ops_dtype(self) -> str:
        """kernel → ops_dtype 归类（基类推导，子类可覆盖）。"""
        return self.attrs_extra.get("op_type") or self.kernel
    
@dataclass
class DecodeLayerSpec:
    name: str
    depth: int = 0
    layer_type: str = "dense"
    sub_layers: list = field(default_factory=list)
    num_layers: int = 1
    params: dict = field(default_factory=dict)

    def add(self, layer: "LayerSpec") -> None:
        self.sub_layers.append(layer)

    @property
    def operators(self) -> list[OperatorSpec]:
        out: list[OperatorSpec] = []
        for sl in self.sub_layers:
            for o in sl.op_specs():
                if o.layer is None:
                    o.layer = self.name
                o.attrs.setdefault("num_layers", self.num_layers)
                out.append(o)
        return out
    

class _KernelLayer(LayerSpec):
    """单个 kernel 的语义子层（1:1 映射旧 build_ops 扁平算子，保持 kernel/attrs 不变）。"""

    def __init__(self, name, kernel, inputs, outputs, *, attrs=None, weight=None, parallel=None):
        super().__init__(name=name, inputs=list(inputs), outputs=list(outputs),
                         weight=weight,
                         kernel=kernel, attrs_extra=dict(attrs or {}),
                         parallel=parallel or ParallelSpec(),)

    
_QUANT_DTYPES = ("fp8", "fp8_e4m3", "fp8_e5m2", "int8", "fp4")


class LinearLayer(LayerSpec):
    def __init__(self, name, inputs=None, outputs=None, *, op_type="", weight=None,
                 bias=None, parallel=None, attrs_extra=None, act_quant=None):
        # act_quant：None=按权重 dtype 自动判定（fp8/int8 族 → 在线量化）；
        # ""=强制关闭；"fp8" 等=强制开启。
        self.act_quant = act_quant
        self._act_inputs = list(inputs or [])
        attrs_extra=attrs_extra or {}
        attrs_extra["BT"] = True
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         weight=[weight, bias],
                         parallel=parallel or ParallelSpec(),
                         attrs_extra=attrs_extra or {}, kernel=op_type or name.split("_")[-1])

    def _resolved_act_quant(self) -> str:
        if self.act_quant is not None:
            return self.act_quant
        ws = [w for w in (self.weight if isinstance(self.weight, list) else [self.weight])
              if isinstance(w, WeightSpec)]
        return ws[0].dtype if ws and ws[0].dtype in _QUANT_DTYPES else ""

    def op_specs(self) -> list[OperatorSpec]:
        ops = super().op_specs()
        ws = [w for w in (self.weight if isinstance(self.weight, list) else [self.weight])
              if isinstance(w, WeightSpec)]          # buffer 亦提供 dims 供访存 attrs
        if ws:
            ops[0].attrs["weight_dims"] = list(ws[0].dims)
            ops[0].attrs["weight_dtype"] = ws[0].dtype
        aq = self._resolved_act_quant()
        if not aq or not ws:
            return ops
        # fp8/int8 权重：插 QuantOp(x→x_quant,x_scale) + QuantMatmulOp
        # (x_quant, x_scale, weight_quant, weight_scale)
        w = ws[0]
        x_q, x_s = f"{self.name}_x_quant", f"{self.name}_x_scale"
        quant = create_operator(f"{self.name}_quant", "quant", list(self._act_inputs),
                                [x_q, x_s],
                                {"op_type": "act_quant", "quant_dtype": aq, "group_wise": (w.quant_block[-1] if w.quant_block else None)})
        attrs = dict(ops[0].attrs)
        qmm = create_operator(self.name, "quant_matmul",
                              [x_q, x_s, w.name, f"{w.name}_scale"],
                              list(self.outputs), attrs)
        return [quant, qmm]


class VocabEmbeddingLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, weight=None, parallel=None):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         weight=weight,
                         parallel=parallel or ParallelSpec(mode="column", axis=0), kernel="embedding")
        if weight is not None:
            weight.kind = "embed"


class ParallelLmLayer(LinearLayer):
    def __init__(self, name, inputs, outputs, *, weight=None, parallel=None):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         weight=weight,
                         parallel=parallel or ParallelSpec(mode="column", axis=0), op_type="lm_head")
        if weight is not None:
            weight.kind = "lm_head"
            
    def op_specs(self) -> list[OperatorSpec]:
        if not self.kernel:
            raise NotImplementedError(f"op_specs() not implemented for {type(self).__name__}")
        if not self.attrs_extra.get("op_type") and self.kernel:
            self.attrs_extra["op_type"] = self.kernel
        attrs = {"tp": self.parallel.mode, **self.attrs_extra}
        if self.parallel.out_per_card is not None:
            attrs["out_dim_per_card"] = self.parallel.out_per_card
        if self.parallel.num_heads_per_card is not None:
            attrs["num_heads_per_card"] = self.parallel.num_heads_per_card
        if self.parallel.num_kv_heads_per_card is not None:
            attrs["num_kv_heads_per_card"] = self.parallel.num_kv_heads_per_card
        # last-token gather：仅采样位置进入 lm_head（logits [b,1,vocab]）
        index_array_op = create_operator(f"{self.name}_index_array", "index_array",
                                         [self.inputs[0]],
                                         [f"{self.inputs[0]}_index_array"],
                                         {"axis": [1], "shapes": [1]})
        lm_head_op = create_operator(self.name, self.ops_dtype,
                                     [f"{self.inputs[0]}_index_array", *self.inputs[1:]],
                                     list(self.outputs), attrs)
        return [index_array_op, lm_head_op]


class NormLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, hidden=0, eps=1e-6, affine=True, op_type="rmsnorm",
                 wkind="layers"):

        self.hidden = hidden
        self.eps = eps
        self.affine = affine
        # R18：norm 权重（per-feature scale，h 个）计入 spec 承载，
        # 使 ModelSpec.weight_stats 与 profile.count 的 per-layer norm 项一致。
        self.weight = (WeightSpec(name=f"{name}.weight", dims=[hidden])
                       if affine and hidden else None)
        super().__init__(name=name, inputs=inputs, outputs=outputs, weight=self.weight, kernel=op_type)
        if self.weight is not None:
            self.weight.kind = wkind


class RopeLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, head_dim=0, rotary_dim=None, theta=10000.0, max_position_embeddings=0):
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.theta = theta
        self.max_position_embeddings=max_position_embeddings
        self.weight = WeightSpec(name=f"{name}.weight", dims=[self.max_position_embeddings, self.rotary_dim])
        self.weight.buffer = True      # rope 预计算表：非参数张量，不进 weight_stats
        super().__init__(name=name, inputs=inputs, outputs=outputs, weight=self.weight, kernel="rope")


class AttentionLayer(LayerSpec):
    def __init__(self, name, inputs, outputs, *, impl="sdpa", num_heads=0, num_kv_heads=0,
                 head_dim=0, parallel=None, mla_attrs=None, **extra):
        kernel = {"sdpa": "attn", "sliding": "attn", "mla": "attn_mla",
                  "sparse_attn": "sparse_attn"}.get(impl, "attn")
        # sdpa/sliding 拥有独立 v（d_v = head_dim）；mla/sparse 为吸收态（无 v 项）
        if impl in ("sdpa", "sliding"):
            extra.setdefault("v_head_dim", head_dim)
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel or ParallelSpec(), kernel=kernel,
                         attrs_extra={"head_dim": head_dim, **extra})
        self.impl = impl
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.mla_attrs = mla_attrs or {}

    def op_specs(self) -> list[OperatorSpec]:
        (o,) = super().op_specs()
        o.attrs["num_heads"] = self.num_heads            # 模型级 head 数（FLOPs 口径）
        o.attrs["num_kv_heads"] = self.num_kv_heads            # 模型级 head 数（FLOPs 口径）
        if o.attrs.get("num_heads_per_card") is None:
            o.attrs["num_heads_per_card"] = self.num_heads
        o.attrs["num_kv_heads_per_card"] = (self.parallel.num_kv_heads_per_card
                                            or self.num_kv_heads)
        if self.mla_attrs and self.impl in ("mla", "sparse_attn"):
            o.attrs.update(self.mla_attrs)
        return [o]


class MixtureOfExpertsLayer(LayerSpec):
    """MoE 层：routed w13/w2（active=topk 份额）+ shared{i} 独立 WeightSpec
    （dims[0]=1、恒激活）；算子三件套 gateup(matmul) / silu_mul / down(matmul)，
    fp8 权重时 gateup/down 前各插 QuantOp、matmul 走 quant_matmul。"""

    def __init__(self, name, inputs, outputs, *, num_experts=0, num_experts_per_tok=1,
                 shared_experts=0, intermediate=0, hidden_size=0, weight=None,
                 parallel=None, fused=True, weight_kind="routed_experts",
                 act_quant=None, quant=None, mlp_type=None, vocab_size=None):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel or ParallelSpec(mode="experts"),
                         kernel="moe_experts", attrs_extra={
                             "num_experts": num_experts,
                             "num_experts_per_tok": num_experts_per_tok,
                             "topk": num_experts_per_tok+shared_experts if fused else num_experts_per_tok,
                             "num_shared_experts": shared_experts,
                             "intermediate": intermediate,
                             "hidden_size": hidden_size,
                             "fused": fused})
        self.mlp_type = mlp_type
        dtype = getattr(weight, "dtype", "bf16") if weight is not None else "bf16"
        # routed：仅路由专家（shared 不并入，避免 dims[0] 双计）
        w13 = WeightSpec(name=f"{name}.w13.weight",
                         dims=[num_experts+shared_experts, hidden_size, 2 * intermediate],
                         dtype=dtype, kind=weight_kind)
        w13.active_params = (num_experts_per_tok+shared_experts) * hidden_size * 2 * intermediate
        w2 = WeightSpec(name=f"{name}.w2.weight",
                        dims=[num_experts+shared_experts, intermediate, hidden_size],
                        dtype=dtype, kind=weight_kind)
        w2.active_params = (num_experts_per_tok+shared_experts) * intermediate * hidden_size
        weights = [w13, w2]
        # if aq:
        #     gateup_weights.append(f"{w13.name}_scale")
        #     down_weights.append(f"{w2.name}_scale")
        #     weights = [w, w for w in weights]
        
        self.weight = weights
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.shared_experts = shared_experts
        self.intermediate = intermediate
        self.fused = fused
        # R25：scale 随 weight 管理——持有 QuantSpec 的层在构造时绑定 scale
        if quant is not None:
            for w in weights:
                w.bind_scale(quant)
        # act_quant：None=不插 quant 对（MoE 专家计算走 per-expert 组量化，
        # 图结构保持 topk/gateup/silu/down 算子序）；显式传入 "fp8" 等才启用
        self.act_quant = act_quant
        if self.mlp_type == "hash_moe":
            tid2eid = WeightSpec(name=f"{name}.tid2eid.weight",
                                dims=[vocab_size, self.num_experts_per_tok],
                                dtype="int32", kind=weight_kind)
            tid2eid.buffer = True     # token-id→expert 查找表：路由元数据，非参数
            weights.append(tid2eid)

    def _resolved_act_quant(self) -> str:
        if self.act_quant is not None:
            return self.act_quant
        ws = [w for w in (self.weight if isinstance(self.weight, list) else [self.weight])
                if isinstance(w, WeightSpec)]
        return ws[0].dtype if ws and ws[0].dtype in _QUANT_DTYPES else ""

    def op_specs(self) -> list[OperatorSpec]:
        attrs = {"tp": self.parallel.mode, **self.attrs_extra}
        if self.parallel.out_per_card is not None:
            attrs["out_dim_per_card"] = self.parallel.out_per_card
        if self.parallel.num_heads_per_card is not None:
            attrs["num_heads_per_card"] = self.parallel.num_heads_per_card
        if self.parallel.num_kv_heads_per_card is not None:
            attrs["num_kv_heads_per_card"] = self.parallel.num_kv_heads_per_card
        # topkop
        
        topk_ids = f"{self.name}_moe_topk_ids"
        topk_weights = f"{self.name}_moe_topk_weights"
        if self.mlp_type == "hash_moe":
            # V4 hash_moe 路由由 token id 查 tid2eid 表（无 router 权重参数）
            tid2eid = self.weight[-1]
            topk = create_operator(f"{self.name}_hash_moe_router", "hash_moe_router",
                                    [self.inputs[1], "input_ids", tid2eid.name],
                                    [topk_weights, topk_ids], attrs=attrs)
        else:
            topk = create_operator(f"{self.name}_moe_topk", "topk",
                                            [self.inputs[1]], [topk_weights, topk_ids], attrs)
        w13, w2 = self.weight[0], self.weight[1]
        # shared 已融合进 w13/w2（R26）；fp8 时附 scale 张量输入（scale 随 weight
        # 管理，R25：WeightSpec.scale_dims）
        gateup_weights = [w13.name]
        down_weights = [w2.name]
        aq = self._resolved_act_quant()
        if aq:
            gateup_weights.append(f"{w13.name}_scale")
            down_weights.append(f"{w2.name}_scale")

        gateup_out = f"{self.name}_moe_gateup_output"
        if aq:
            gq_out, gq_scale = f"{self.name}_gateup_x_quant", f"{self.name}_gateup_x_scale"
            gq = create_operator(f"{self.name}_gateup_act", "quant",
                                 [self.inputs[0]], [gq_out, gq_scale],
                                 {"op_type": "act_quant", "quant_dtype": aq, "group_wise": (w13.quant_block[-1] if w13.quant_block else None)})
            gateup = create_operator(f"{self.name}_moe_gateup", "quant_group_matmul",
                                     [gq_out, gq_scale] + gateup_weights+[topk_ids], [gateup_out], attrs)
        else:
            gateup = create_operator(f"{self.name}_moe_gateup", "group_matmul",
                                     [self.inputs[0]] + gateup_weights+[topk_ids], [gateup_out], attrs)
        gateup.attrs["weight_dtype"] = w13.dtype
        gateup.attrs["weight_dims"] = list(w13.dims)
        gateup.attrs["hidden_out"] = 2 * self.intermediate
        gateup.attrs["num_experts_per_card"] = self.parallel.out_per_card or self.num_experts
        gateup.attrs["op_type"] = "moe_gateup"
        act_out = f"{self.name}_moe_activation_output"
        act = create_operator(f"{self.name}_moe_activation", "silu_mul",
                              [gateup_out], [act_out], {})
        down_out = f"{self.name}_moe_down_output"
        if aq:
            dq_out, dq_scale = f"{self.name}_down_x_quant", f"{self.name}_down_x_scale"
            dq = create_operator(f"{self.name}_down_act", "quant",
                                 [act_out], [dq_out, dq_scale],
                                 {"op_type": "act_quant", "quant_dtype": aq, "group_wise": (w2.quant_block[-1] if w2.quant_block else None)})
            down = create_operator(f"{self.name}_moe_down", "quant_group_matmul",
                                   [dq_out, dq_scale] + down_weights+[topk_ids], [down_out], attrs)
        else:
            down = create_operator(f"{self.name}_moe_down", "group_matmul",
                                   [act_out] + down_weights+[topk_ids], [down_out], attrs)
        down.attrs["weight_dtype"] = w2.dtype
        down.attrs["weight_dims"] = list(w2.dims)
        down.attrs["hidden_out"] = w2.dims[2]
        down.attrs["num_experts_per_card"] = self.parallel.out_per_card or self.num_experts
        down.attrs["op_type"] = "moe_down"
        moe_reduce = create_operator(f"{self.name}_moe_reduce", "moe_reduce",
                        [down_out, topk_weights], list(self.outputs), {"axis":[-2]})
        if aq:
            return [topk, gq, gateup, act, dq, down, moe_reduce]
        return [topk, gateup, act, down, moe_reduce]
    

def _layers_dtype(meta) -> str:
    """generic 层权重 dtype：layer_dtypes(mlp) > quant.method（fp8 模型 → fp8）。"""
    return resolve_component_dtype(meta, "layers", meta.quant.method)


def _wq(meta, name: str, dims, kind: str) -> WeightSpec:
    """generic builder 权重：dtype 解析 + scale 绑定（R25，随 weight 管理）。"""
    w = WeightSpec(name=name, dims=list(dims), dtype=_layers_dtype(meta), kind=kind)
    w.bind_scale(meta.quant)
    return w


def _qkv_layer(meta, tp_size, li, expand, p):
    h = meta.hidden_size
    n_out = meta.num_attention_heads + 2 * meta.num_key_value_heads
    qkv_dim = n_out * meta.head_dim
    return LinearLayer(f"layer{li}_qkv" if expand else "layer0_qkv",
                       [p("x_pre")], [p("qkv")], op_type="qkv_proj",
                       weight=_wq(meta, f"layer{li}_qkv.weight", [qkv_dim, h], "layers"),
                       parallel=ParallelSpec(
                           mode="column", out_per_card=qkv_dim // tp_size,
                           num_heads_per_card=meta.num_attention_heads // tp_size,
                           num_kv_heads_per_card=meta.num_key_value_heads // tp_size),
                       attrs_extra=dict(mode="column", axis=0))


# 命名契约（折叠 vs 展开，与 dump_dot/infershape/builder 断言兼容）：
#   折叠(expand=False)：stream 名不带后缀（x_embed, x_pre, qkv, qkv_rot, ctx,
#       attn_out, y_attn, x_post, up_gate, act, mlp_out, y_mlp），layer 名 "layer0"，
#       attrs["num_layers"]=L。
#   展开(expand=True)：每个 li 独立 DecodeLayerSpec，stream 名带 "_l{li}"
#      （x_pre_l{li}, qkv_l{li}, ..., y_mlp_l{li}），layer 名 f"layer{li}"。
def _stream(spec_name: str, li: int, expand: bool) -> str:
    return f"{spec_name}_l{li}" if expand else spec_name


@register_layer("dense")
def _dense_decode_layer(meta: ModelMeta, tp_size: int, li: int, expand: bool) -> DecodeLayerSpec:
    h = meta.hidden_size
    ih = meta.intermediate_size
    mpe = meta.max_position_embeddings
    qk_rope_head_dim = meta.qk_rope_head_dim
    p = (lambda s: _stream(s, li, expand))
    inp_pre = "x_embed" if li == 0 else _stream("y_mlp", li - 1, expand)
    inp_pos = "x_pos"
    if li > 0:
        inp_pre_residual = _stream("y_attn_residual", li - 1, expand)
    layers = [
        NormLayer(f"norm_pre{li}" if expand else "norm_pre", [inp_pre], [p("x_pre")], hidden=h) if li == 0 else NormLayer(f"norm_pre{li}" if expand else "norm_pre", [inp_pre, inp_pre_residual], [p("x_pre"), p("x_pre_residual")], hidden=h),
        _qkv_layer(meta, tp_size, li, expand, p),
        _KernelLayer(f"layer{li}_qkv_split", "split",
                                         [p("qkv")], [p("q"), p("k"), p("v")],
                                         attrs={"axis":-1, "split_ratio":[meta.num_attention_heads/meta.num_key_value_heads, 1,1]}),
        RopeLayer(f"layer{li}_rotary" if expand else "layer0_rotary",
                  [inp_pos, p("q"), p("k")], [p("q_o"), p("k_o")], head_dim=meta.head_dim, max_position_embeddings=mpe, rotary_dim=qk_rope_head_dim),
        AttentionLayer(f"layer{li}_attn" if expand else "layer0_attn",
                       [p("q_o"), p("k_o"), p("v")], [p("ctx")],
                       impl="sdpa", num_heads=meta.num_attention_heads,
                       num_kv_heads=meta.num_key_value_heads, head_dim=meta.head_dim,
                       parallel=ParallelSpec(
                           mode="kv_heads",
                           num_heads_per_card=meta.num_attention_heads // tp_size,
                           num_kv_heads_per_card=meta.num_key_value_heads // tp_size)),
        LinearLayer(f"layer{li}_o" if expand else "layer0_o_proj",
                    [p("ctx")], [p("attn_out")], op_type="o_proj",
                    weight=_wq(meta, f"layer{li}_o.weight", [h, meta.num_attention_heads * meta.head_dim], "layers"),
                    parallel=ParallelSpec(mode="row", axis=1)),
        NormLayer(f"layer{li}_norm_post" if expand else "layer0_norm_post",
                  [p("attn_out"), p("x_pre") if li == 0 else p("x_pre_residual")], [p("x_post"), p("y_attn_residual")], hidden=h),
        LinearLayer(f"layer{li}_gateup" if expand else "layer0_gate_up",
                            [p("x_post")], [p("gateup_out")], op_type="gateup_proj",
                            weight=_wq(meta, f"layer{li}_gateup.weight", [ih*2, h], "layers"),
                            parallel=ParallelSpec(mode="column", axis=0)),
        _KernelLayer(f"layer{li}_activation", "silu_mul",
                                 [p("gateup_out")], [p("act")],
                                 attrs={}),
        LinearLayer(f"layer{li}_down" if expand else "layer0_down",
                    [p("act")], [p("y_mlp")], op_type="down_proj",
                    weight=_wq(meta, f"layer{li}_down.weight", [h, ih], "layers"),
                    parallel=ParallelSpec(mode="row", axis=1)),
    ]
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0", depth=li,
                         layer_type="dense", num_layers=1 if expand else meta.num_hidden_layers)
    for l in layers:
        dl.add(l)
    return dl


@register_layer("moe")
def _moe_decode_layer(meta: ModelMeta, tp_size: int, li: int, expand: bool) -> DecodeLayerSpec:
    h = meta.hidden_size
    mi = meta.moe_intermediate_size or meta.intermediate_size
    mpe = meta.max_position_embeddings
    qk_rope_head_dim = meta.qk_rope_head_dim
    n_experts = meta.num_experts or 0
    p = (lambda s: _stream(s, li, expand))
    inp_pre = "x_embed" if li == 0 else _stream("y_mlp", li - 1, expand)
    inp_pos = "x_pos"
    if li > 0:
        inp_pre_residual = _stream("y_attn_residual", li - 1, expand)
    layers = [
        NormLayer(f"norm_pre{li}" if expand else "norm_pre", [inp_pre], [p("x_pre")], hidden=h) if li == 0 else NormLayer(f"norm_pre{li}" if expand else "norm_pre", [inp_pre, inp_pre_residual], [p("x_pre"), p("x_pre_residual")], hidden=h),
        _qkv_layer(meta, tp_size, li, expand, p),
        _KernelLayer(f"layer{li}_qkv_split", "split",
                                            [p("qkv")], [p("q"), p("k"), p("v")],
                                            attrs={"axis":-1, "split_ratio":[meta.num_attention_heads/meta.num_key_value_heads, 1,1]}),
        
        RopeLayer(f"layer{li}_rotary" if expand else "layer0_rotary",
                    [inp_pos, p("q"), p("k")], [p("q_o"), p("k_o")], head_dim=meta.head_dim, max_position_embeddings=mpe, rotary_dim=qk_rope_head_dim),
        AttentionLayer(f"layer{li}_attn" if expand else "layer0_attn",
                        [p("q_o"), p("k_o"), p("v")], [p("ctx")],
                        impl="sdpa", num_heads=meta.num_attention_heads,
                        num_kv_heads=meta.num_key_value_heads, head_dim=meta.head_dim,
                        parallel=ParallelSpec(
                            mode="kv_heads",
                            num_heads_per_card=meta.num_attention_heads // tp_size,
                            num_kv_heads_per_card=meta.num_key_value_heads // tp_size)),
        LinearLayer(f"layer{li}_o" if expand else "layer0_o_proj",
                    [p("ctx")], [p("attn_out")], op_type="o_proj",
                    weight=_wq(meta, f"layer{li}_o.weight", [h, meta.num_attention_heads * meta.head_dim], kind="layers"),
                    parallel=ParallelSpec(mode="row", axis=1)),
        NormLayer(f"layer{li}_norm_post" if expand else "layer0_norm_post",
                    [p("attn_out"), p("x_pre") if li == 0 else p("x_pre_residual")], [p("x_post"), p("y_attn_residual")], hidden=h),
        LinearLayer(f"layer{li}_moe_router" if expand else "layer0_moe_router",
                            [p("x_post")], [p("routing")], op_type="matmul",
                            weight=_wq(meta, f"layer{li}_moe_router.weight", [n_experts, h], kind="layers"),
                            ),
        MixtureOfExpertsLayer(f"layer{li}_moe" if expand else "layer0_moe",
                              [p("x_post"), p("routing")], [p("y_mlp")],
                              num_experts=n_experts,
                              num_experts_per_tok=meta.num_experts_per_tok or 1,
                              intermediate=mi,
                              hidden_size=h,
                              weight=WeightSpec(f"layer{li}_moe.weight", [mi * n_experts, h],
                                                dtype=_layers_dtype(meta)),
                              quant=meta.quant,
                              parallel=ParallelSpec(mode="experts",
                                                    out_per_card=n_experts // tp_size),
                              fused=True,
                              weight_kind="layers"),
    ]
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0", depth=li,
                         layer_type="moe", num_layers=1 if expand else meta.num_hidden_layers)
    for l in layers:
        dl.add(l)
    return dl



    
