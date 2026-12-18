"""语义层算子基座：WeightSpec/ParallelSpec/LayerSpec 体系与通用层实现。

定义权重承载（WeightSpec：dims/dtype/scale/切分轴）、并行切分（ParallelSpec：
column/row/experts 等模式与通信算子）以及 Linear/Norm/Attention/MoE/
ParallelLmLayer 等通用 LayerSpec；generic dense/moe 解码层 builder 也在此注册。
"""
import math
import copy

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from functools import reduce
from abc import ABC, abstractmethod
from ..operators import OperatorSpec, create_operator
from ...comm.quant import DTYPE_BYTES, _BLOCKED_DTYPES
from ..registry import _layer_registry, register_layer
from ..metadata import ModelMeta, resolve_component_dtype
from ...config.config import ParallelConfig


@dataclass
class WeightSpec:
    """单张权重张量规格：参数量/dtype/量化 scale/并行切分轴的单一来源。

    显存与 FLOPs 估算均从 dims × dtype 推导（R18：权重承载不走 profile 公式）；
    active_params 用于 MoE 稀疏口径（激活参数 ≠ 全量参数）。"""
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
    shard_axis: int | None = None         # R29：并行权重切分维（column/experts→0，row→1）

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
    """层内并行切分描述：切分模式/轴/world_size 及切分引入的通信算子类型。

    communication_ops_type 非 None 且 world_size>1 时，op_specs 会在计算算子后
    追加对应通信算子（allreduce/allgather/dispatch/combine…）。"""
    mode: str = None                     # column | row | kv_heads | experts | None
    axis: int = 0
    # out_per_card: int | None = None
    # num_heads_per_card: int | None = None
    # num_kv_heads_per_card: int | None = None
    world_size: int = 1
    communication_ops_type: str | None = None
    communication_ops_axis: int = -1


@dataclass
class LayerSpec:
    """语义层基类：持有权重/输入输出张量名/并行规格，展开为算子序列（op_specs）。

    __post_init__ 把 weight 名追加进 inputs（R21：权重必须被计算算子消费）；
    layer_name 与 name 分离，用于 PP 多 stage 时区分张量前缀与算子命名。"""
    name: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    attrs_extra: dict = field(default_factory=dict)
    kernel: str = ""                       # 展开 kernel op_type（空=多个 kernel 需覆盖 op_specs
    weight: list[WeightSpec]| WeightSpec | None = None
    parallel_spec: ParallelSpec = field(default_factory=ParallelSpec)
    layer_name: str = ""
    
    def __post_init__(self):
        self.layer_name = self.name # 用来避免pp size时增加多stage时，区分layer_name（表示layer和operator的name）和name用来创建内部tensor的name前缀
        self.activate_inputs = copy.deepcopy(self.inputs)
        if self.weight is None:
            return
        elif isinstance(self.weight, WeightSpec):
            self.inputs.append(self.weight.name)
        else:
            self.inputs.extend([w.name for w in self.weight if isinstance(w, WeightSpec)])

    def op_specs(self) -> list[OperatorSpec]:
        """单 kernel 层默认展开：一个 create_operator（attrs 缺省 op_type=kernel）。"""
        if not self.kernel:
            raise NotImplementedError(f"op_specs() not implemented for {type(self).__name__}")
        if not self.attrs_extra.get("op_type") and self.kernel:
            self.attrs_extra["op_type"] = self.kernel
        attrs = self.attrs_extra
        return [create_operator(self.layer_name, self.ops_dtype,
                                list(self.inputs), list(self.outputs), attrs)]

    @property
    def ops_dtype(self) -> str:
        """kernel → ops_dtype 归类（基类推导，子类可覆盖）。"""
        return self.attrs_extra.get("op_type") or self.kernel

    def _mark_weight_shard(self) -> None:
        """R29：按 ParallelSpec 标注权重切分维（column/experts→0，row→1）。"""
        spec = self.parallel_spec
        mode = getattr(spec, "mode", None) if spec is not None else None
        ws = self.weight if isinstance(self.weight, list) else [self.weight]
        for w in ws:
            if not isinstance(w, WeightSpec):
                continue
            if mode == "column":
                w.shard_axis = spec.axis or 0
            elif mode == "row":
                w.shard_axis = spec.axis or 1
            elif mode == "experts":
                w.shard_axis = 0

    def _append_parallel_comm(self, ops) -> list:
        """R29：row 并行输出 → allreduce（原位）；其余并行由子类处理。"""
        communication_op = self._generate_parallel_comm(f"{self.layer_name}", ops[-1].outputs, list(self.outputs), self.parallel_spec)
        if communication_op is not None:
            # update pre ops output and communication_op inputs, add suffix
            suffix="communication"
            for idx, _ in enumerate(ops[-1].outputs):
                communication_op.inputs[idx] = ops[-1].outputs[idx] = f"{ops[-1].outputs[idx]}_{suffix}"
                
            ops.append(communication_op)
        return ops
    
    def _generate_parallel_comm(self, name, input_list, output_list, parallel_spec) -> OperatorSpec:
        """R29：row 并行输出 → allreduce（原位）；其余并行由子类处理。"""
        self._mark_weight_shard()
        if parallel_spec is None:
            return None
        world_size = parallel_spec.world_size
        communication_ops_type = parallel_spec.communication_ops_type
        if communication_ops_type is not None and world_size>1:
            return create_operator(f"{name}_{communication_ops_type}", communication_ops_type,
                                        list(input_list), list(output_list), {"world_size": world_size, "communication_ops_axis": parallel_spec.communication_ops_axis})
        return None
    
@dataclass
class DecodeLayerSpec:
    """单层解码块容器：聚合多个 LayerSpec，折叠模式下 num_layers 记录重复层数。

    operators 展开时给每个算子补 layer 归属与 attrs["num_layers"]，
    供 infershape 按 num_layers 倍增 FLOPs/权重。"""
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
                         parallel=parallel,)

    
_QUANT_DTYPES = ("fp8", "fp8_e4m3", "fp8_e5m2", "int8", "fp4")


class BaseLinearLayer(LayerSpec):
    """线性层基类：TP 切分（postprocess_weight_info 直接除 tp_size）+ 可选在线量化。

    op_specs 在 fp8/int8 权重时展开为 QuantOp + quant_matmul 二算子；
    子类仅决定 ParallelSpec（column 无通信 / row 输出 allreduce）。"""

    def __init__(self, name, inputs=None, outputs=None, *, op_type="", weight=None,
                 bias=None, parallel=None, attrs_extra=None, act_quant=None, parallel_spec=None):
        # act_quant：None=按权重 dtype 自动判定（fp8/int8 族 → 在线量化）；
        # ""=强制关闭；"fp8" 等=强制开启。
        self.act_quant = act_quant
        self._act_inputs = list(inputs or [])
        attrs_extra=attrs_extra or {}
        attrs_extra["BT"] = True
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         weight=[weight, bias],
                         parallel=parallel,
                         attrs_extra=attrs_extra or {}, kernel=op_type or name.split("_")[-1],
                         parallel_spec=parallel_spec)
        self._mark_weight_shard()
        self.postprocess_weight_info()
        
    def postprocess_weight_info(self):
        """按 ParallelSpec 对权重 dims/scale_dims 做单卡切分（axis 维 ÷ tp_size）。"""
        if self.parallel_spec is None:
            return
        tp_size = self.parallel_spec.world_size
        axis = self.parallel_spec.axis
        assert axis >= 0, f'axis must be more than -1'
        if tp_size > 1:
            if isinstance(self.weight, WeightSpec):
                if len(self.weight.dims) > axis:
                    self.weight.dims[axis] = math.ceil(self.weight.dims[axis]/tp_size)
                    if self.weight.scale_dims is not None:
                        self.weight.scale_dims[axis] = math.ceil(self.weight.scale_dims[axis]/tp_size)
            else:
                for w in self.weight:
                    if not isinstance(w, WeightSpec) or len(w.dims) <= axis:
                        continue
                    w.dims[axis] = math.ceil(w.dims[axis]/tp_size)
                    if w.scale_dims is not None:
                        w.scale_dims[axis] = math.ceil(w.scale_dims[axis]/tp_size)

    def _resolved_act_quant(self) -> str:
        """激活量化决策序：显式 act_quant 优先，否则按权重 dtype 自动判定。"""
        if self.act_quant is not None:
            return self.act_quant
        ws = [w for w in (self.weight if isinstance(self.weight, list) else [self.weight])
              if isinstance(w, WeightSpec)]
        return ws[0].dtype if ws and ws[0].dtype in _QUANT_DTYPES else ""

    def op_specs(self) -> list[OperatorSpec]:
        """线性层展开：普通 matmul 或（量化权重时）QuantOp+quant_matmul，
        末尾按 ParallelSpec 追加通信算子；权重 dims/dtype 写入 attrs 供 infer 取数。"""
        ops = super().op_specs()
        ws = [w for w in (self.weight if isinstance(self.weight, list) else [self.weight])
              if isinstance(w, WeightSpec)]          # buffer 亦提供 dims 供访存 attrs
        if ws:
            ops[0].attrs["weight_dims"] = list(ws[0].dims)
            ops[0].attrs["weight_dtype"] = ws[0].dtype
        aq = self._resolved_act_quant()
        if not aq or not ws:
            return self._append_parallel_comm(ops)
        # fp8/int8 权重：插 QuantOp(x→x_quant,x_scale) + QuantMatmulOp
        # (x_quant, x_scale, weight_quant, weight_scale)
        w = ws[0]
        x_q, x_s = f"{self.name}_x_quant", f"{self.name}_x_scale"
        quant = create_operator(f"{self.layer_name}_quant", "quant", list(self._act_inputs),
                                [x_q, x_s],
                                {"op_type": "act_quant", "quant_dtype": aq, "group_wise": (w.quant_block[-1] if w.quant_block else None)})
        attrs = dict(ops[0].attrs)
        qmm = create_operator(self.layer_name, "quant_matmul",
                              [x_q, x_s, w.name, f"{w.name}_scale"],
                              list(self.outputs), attrs)
        ops = [quant, qmm]
        return self._append_parallel_comm(ops)


class ReplicateLinearLayer(BaseLinearLayer):
    """不做 TP 切分的整份权重线性层（无 ParallelSpec），如 MoE router。"""

    def __init__(self, name, inputs=None, outputs=None, *, op_type="", weight=None,
                 bias=None, parallel=None, attrs_extra=None, act_quant=None):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         op_type=op_type,
                         weight=weight,
                         bias=bias,
                         parallel=parallel,
                         attrs_extra=attrs_extra,
                         act_quant=act_quant
                         )


class ColumnParallelLinearLayer(BaseLinearLayer):
    """列并行（按输出维 axis=0 切权重），各卡输出独立分片、无需通信。"""

    def __init__(self, name, inputs=None, outputs=None, *, op_type="", weight=None,
                 bias=None, parallel=None, attrs_extra=None, act_quant=None):
        parallel_spec = ParallelSpec(mode="column", axis=0, communication_ops_type=None, world_size=parallel.tp_size if parallel is not None else 1)
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         op_type=op_type,
                         weight=weight,
                         bias=bias,
                         parallel=parallel,
                         attrs_extra=attrs_extra,
                         act_quant=act_quant,
                         parallel_spec=parallel_spec,
                         )


class QKVColumnParallelLinearLayer(BaseLinearLayer):
    """QKV 融合投影的列并行层：按 head 粒度切分而非整维均分。

    切分后输出维 = (⌈n_h/tp⌉ + 2·⌈n_kv_h/tp⌉)·hd（q 与 kv 各自按 head 数
    整分），与直接把 (n_h+2·n_kv_h)·hd 均分不同，故覆盖基类切分逻辑。"""

    def __init__(self, name, inputs=None, outputs=None, *, op_type="", weight=None,
                 bias=None, parallel=None, attrs_extra=None, act_quant=None):
        parallel_spec = ParallelSpec(mode="column", axis=0, communication_ops_type=None, world_size=parallel.tp_size if parallel is not None else 1)
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         op_type=op_type,
                         weight=weight,
                         bias=bias,
                         parallel=parallel,
                         attrs_extra=attrs_extra,
                         act_quant=act_quant,
                         parallel_spec=parallel_spec,
                         )
        
    def postprocess_weight_info(self):
        """按 head 粒度切 QKV 权重（覆盖基类整维均分；要求 head 数整除 tp）。"""
        if self.parallel_spec is None:
            return
        tp_size = self.parallel_spec.world_size
        axis = self.parallel_spec.axis
        assert axis >= 0, f'axis must be more than -1'
        n_h = self.attrs_extra.get("num_attention_heads",1)
        n_kv_h = self.attrs_extra.get("num_key_value_heads",1)
        hd = self.attrs_extra.get("head_dim",1)
        
        assert (n_h % tp_size == 0) and \
            (n_kv_h % tp_size == 0), f"n_kv_h: {n_kv_h}, n_h: {n_h} must be divide by tp_size: {tp_size}"
        
        if tp_size > 1:
            if isinstance(self.weight, WeightSpec):
                if len(self.weight.dims) > axis:
                    assert (n_h+2*n_kv_h)*hd == self.weight.dims[axis], f"weight.dims[axis] must be (n_h+2*n_kv_h)*h"
                    split_dim = (math.ceil(n_h/tp_size)+2*math.ceil(n_kv_h/tp_size))*hd
                    self.weight.dims[axis] = split_dim 
                    if self.weight.scale_dims is not None:
                        self.weight.scale_dims[axis] = split_dim
            else:
                for w in self.weight:
                    if not isinstance(w, WeightSpec) or len(w.dims) <= axis:
                        continue
                    assert (n_h+2*n_kv_h)*hd == w.dims[axis], f"weight.dims[axis] must be (n_h+2*n_kv_h)*h"
                    split_dim = (math.ceil(n_h/tp_size)+2*math.ceil(n_kv_h/tp_size))*hd
                    w.dims[axis] = split_dim
                    if w.scale_dims is not None:
                        w.scale_dims[axis] = split_dim

     
class RowParallelLinearLayer(BaseLinearLayer):
    """行并行（按输入维 axis=1 切权重），部分和需 allreduce 合并。"""

    def __init__(self, name, inputs=None, outputs=None, *, op_type="", weight=None,
                 bias=None, parallel=None, attrs_extra=None, act_quant=None):
        parallel_spec = ParallelSpec(mode="row", axis=1, communication_ops_type="allreduce", world_size=parallel.tp_size if parallel is not None else 1)
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         op_type=op_type,
                         weight=weight,
                         bias=bias,
                         parallel=parallel,
                         attrs_extra=attrs_extra,
                         act_quant=act_quant,
                         parallel_spec=parallel_spec
                         )


class VocabEmbeddingLayer(LayerSpec):
    """词嵌入层：vocab 维（axis=0）列并行切分，查表后 allreduce 拼回完整语义。

    embedding 表按 vocab 切每卡只持有词表分片，输出经 allreduce 等价于
    全词表查表求和（各卡只对命中的分片贡献非零行）。"""

    def __init__(self, name, inputs, outputs, *, weight=None, parallel=None):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         weight=weight,
                         parallel=parallel,
                         kernel="embedding")
        self.parallel_spec = ParallelSpec(mode="column", axis=0, communication_ops_type="allreduce", world_size=parallel.tp_size if parallel is not None else 1)
        if weight is not None:
            weight.kind = "embed"
        self.postprocess_weight_info()
            
    def postprocess_weight_info(self):
        """embedding 表按 vocab 维 ÷ tp_size 做单卡切分。"""
        if self.parallel_spec is None:
            return
        tp_size = self.parallel_spec.world_size
        axis = self.parallel_spec.axis
        assert axis >= 0, f'axis must be more than -1'
        if tp_size > 1:
            if isinstance(self.weight, WeightSpec):
                if len(self.weight.dims) > axis:
                    self.weight.dims[axis] = math.ceil(self.weight.dims[axis]/tp_size) 
                    if self.weight.scale_dims is not None:
                        self.weight.scale_dims[axis] = math.ceil(self.weight.scale_dims[axis]/tp_size) 
            else:
                for w in self.weight:
                    if not isinstance(w, WeightSpec) or len(w.dims) <= axis:
                        continue
                    w.dims[axis] = math.ceil(w.dims[axis]/tp_size) 
                    if w.scale_dims is not None:
                        w.scale_dims[axis] = math.ceil(w.scale_dims[axis]/tp_size) 

    def op_specs(self) -> list[OperatorSpec]:
        ops = super().op_specs()
        return self._append_parallel_comm(ops)


class ParallelLmLayer(BaseLinearLayer):
    """lm_head：vocab 维列并行 + 输出 allgather（logits 全 vocab 聚合）。

    与普通 column 层不同，计算前先 index_array 只取 last token 位置
    进入 lm_head（decode 阶段 logits 形状 [b,1,vocab]）。"""

    def __init__(self, name, inputs, outputs, *, weight=None, parallel=None):
        parallel_spec = ParallelSpec(mode="column", axis=0, communication_ops_type="allgather", world_size=parallel.tp_size if parallel is not None else 1, communication_ops_axis=-1)
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         weight=weight,
                         parallel=parallel, op_type="lm_head",
                         parallel_spec=parallel_spec)
        if weight is not None:
            weight.kind = "lm_head"
            
    def op_specs(self) -> list[OperatorSpec]:
        if not self.kernel:
            raise NotImplementedError(f"op_specs() not implemented for {type(self).__name__}")
        if not self.attrs_extra.get("op_type") and self.kernel:
            self.attrs_extra["op_type"] = self.kernel
        attrs = self.attrs_extra
        # last-token gather：仅采样位置进入 lm_head（logits [b,1,vocab]）
        index_array_op = create_operator(f"{self.layer_name}_index_array", "index_array",
                                         [self.inputs[0]],
                                         [f"{self.inputs[0]}_index_array"],
                                         {"axis": [1], "shapes": [1]})
        lm_head_op = create_operator(self.layer_name, self.ops_dtype,
                                     [f"{self.inputs[0]}_index_array", *self.inputs[1:]],
                                     list(self.outputs), attrs)
        ops = [index_array_op, lm_head_op]
        return self._append_parallel_comm(ops)


class NormLayer(LayerSpec):
    """RMSNorm/LayerNorm 层；affine 时权重为 per-feature scale（h 个元素）。"""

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
    """旋转位置编码层：预计算 cos/sin 表形如 [max_position, rotary_dim]，
    标记为 buffer（非参数，不计入权重显存统计）。"""

    def __init__(self, name, inputs, outputs, *, head_dim=0, rotary_dim=None, theta=10000.0, max_position_embeddings=0):
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.theta = theta
        self.max_position_embeddings=max_position_embeddings
        self.weight = WeightSpec(name=f"{name}.weight", dims=[self.max_position_embeddings, self.rotary_dim])
        self.weight.buffer = True      # rope 预计算表：非参数张量，不进 weight_stats
        super().__init__(name=name, inputs=inputs, outputs=outputs, weight=self.weight, kernel="rope")


class AttentionLayer(LayerSpec):
    """fused 注意力层：impl 决定 kernel（sdpa/sliding→attn，mla→attn_mla，
    sparse_attn→sparse_attn）；TP 时按 head 数整分（attrs 内 num_heads/num_kv_heads）。"""

    def __init__(self, name, inputs, outputs, *, impl="sdpa", num_heads=0, num_kv_heads=0,
                 head_dim=0, parallel=None, **extra):
        kernel = {"sdpa": "attn", "sliding": "attn", "mla": "attn_mla",
                  "sparse_attn": "sparse_attn"}.get(impl, "attn")
        # sdpa/sliding 拥有独立 v（d_v = head_dim）；mla/sparse 为吸收态（无 v 项）
        if impl in ("sdpa", "sliding"):
            extra.setdefault("v_head_dim", head_dim)
        extra["num_heads"] = num_heads
        extra["num_kv_heads"] = num_kv_heads
        extra["head_dim"] = head_dim
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel, kernel=kernel,
                         attrs_extra={"head_dim": head_dim, **extra})
        self.parallel_spec = ParallelSpec(world_size=parallel.tp_size if parallel is not None else 1)
        self.postprocess_headnum_info()
        
    def postprocess_headnum_info(self):
        """TP 切分只改 attrs 里的 head 数（注意力无独立权重张量），q/kv 各除 tp。"""
        if self.parallel_spec is None:
            return
        tp_size = self.parallel_spec.world_size
        assert (self.attrs_extra["num_heads"] % tp_size == 0), f"n_kv_h: {self.attrs_extra['num_heads']} must be divide by tp_size: {tp_size}"
        self.attrs_extra["num_heads"] = math.ceil(self.attrs_extra["num_heads"]/tp_size)
        self.attrs_extra["num_kv_heads"] = math.ceil(self.attrs_extra["num_kv_heads"]/tp_size)
        

class MixtureOfExpertsLayer(LayerSpec):
    """MoE 层：routed w13/w2（active=topk 份额）+ shared{i} 独立 WeightSpec
    （dims[0]=1、恒激活）；算子三件套 gateup(matmul) / silu_mul / down(matmul)，
    fp8 权重时 gateup/down 前各插 QuantOp、matmul 走 quant_matmul。"""

    def __init__(self, name, inputs, outputs, *, num_experts=0, num_experts_per_tok=1,
                 shared_experts=0, intermediate=0, hidden_size=0, weight=None,
                 parallel=None, fused=True, weight_kind="routed_experts",
                 act_quant=None, quant=None, mlp_type=None, vocab_size=None):
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel,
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
        self.topk_per_token = num_experts_per_tok+shared_experts if fused else num_experts_per_tok
        # R29：专家维切分标注
        for w in weights:
            w.shard_axis = 0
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
        self.ep_size = parallel.ep_size if parallel is not None else 1
        self.tp_size = math.ceil((parallel.tp_size*parallel.cp_size) / self.ep_size) if parallel is not None else 1
        
        self.dispatch_parallel_spec = None
        self.combined_parallel_spec = None
        self.tp_parallel_spec = None
        if self.ep_size > 1:
            self.dispatch_parallel_spec = ParallelSpec(mode="column", axis=0, communication_ops_type="dispatch", world_size=self.ep_size, communication_ops_axis=0)
            self.combined_parallel_spec = ParallelSpec(mode="column", axis=0, communication_ops_type="combine", world_size=self.ep_size, communication_ops_axis=0)
        if self.tp_size > 1:
            self.tp_parallel_spec = ParallelSpec(mode="row", axis=1, communication_ops_type="allreduce", world_size=self.tp_size)
        self.postprocess_weight_info()
            
    def postprocess_weight_info(self):
        """MoE 双重切分：EP 先按专家维（axis=0）均分，TP 再按中间维切
        （w13 切输出 axis=2，w2 切输入 axis=1）。"""
        if self.ep_size > 1:
            axis = self.dispatch_parallel_spec.axis
            assert axis >= 0, f'axis must be more than -1'
            if isinstance(self.weight, WeightSpec):
                if len(self.weight.dims) > axis:
                    self.weight.dims[axis] = math.ceil(self.weight.dims[axis]/self.ep_size) 
                    if self.weight.scale_dims is not None:
                        self.weight.scale_dims[axis] = math.ceil(self.weight.scale_dims[axis]/self.ep_size)
            else:
                for w in self.weight:
                    if not isinstance(w, WeightSpec) or len(w.dims) <= axis:
                        continue
                    w.dims[axis] = math.ceil(w.dims[axis]/self.ep_size) 
                    if w.scale_dims is not None:
                        w.scale_dims[axis] = math.ceil(w.scale_dims[axis]/self.ep_size)
        if self.tp_size > 1:
            assert self.tp_parallel_spec.axis >= 0, f'axis must be more than -1'
            # w13（gateup，列并行）切输出中间维 axis=2；w2（down，行并行）切输入
            # 中间维 axis=1——down 输入是 gateup/silu 后的单卡中间激活（i/tp），
            # 内维必须随之切分；其余权重（如 tid2eid）不参与 TP 切分。
            for w, ax in zip(self.weight[:2], (2, 1)):
                w.dims[ax] = math.ceil(w.dims[ax]/self.tp_size)
                if w.scale_dims is not None:
                    w.scale_dims[ax] = math.ceil(w.scale_dims[ax]/self.tp_size)
            
    def _generate_parallel_comm(self, name, input_list, output_list, parallel_spec) -> OperatorSpec:
        """R29：row 并行输出 → allreduce（原位）；其余并行由子类处理。"""
        if parallel_spec is None:
            return None
        world_size = parallel_spec.world_size
        communication_ops_type = parallel_spec.communication_ops_type
        if communication_ops_type is not None and world_size>1:
            return create_operator(name, communication_ops_type,
                                        list(input_list), list(output_list), {"world_size": world_size, "communication_ops_axis": parallel_spec.communication_ops_axis})
        return None

    def _resolved_act_quant(self) -> str:
        """激活量化决策序：显式 act_quant 优先；MoE 默认关闭（组量化走算子内部）。"""
        if self.act_quant is not None:
            return self.act_quant
        ws = [w for w in (self.weight if isinstance(self.weight, list) else [self.weight])
                if isinstance(w, WeightSpec)]
        return ws[0].dtype if ws and ws[0].dtype in _QUANT_DTYPES else ""

    def op_specs(self) -> list[OperatorSpec]:
        """展开 MoE 算子链：topk → unsqueeze/expand → [dispatch] → gateup →
        silu_mul → down → [allreduce] → [combine] → moe_reduce，aq 时插 quant 对。"""
        attrs = self.attrs_extra

        topk_ids = f"{self.name}_moe_topk_ids"
        topk_weights = f"{self.name}_moe_topk_weights"
        if self.mlp_type == "hash_moe":
            # V4 hash_moe 路由由 token id 查 tid2eid 表（无 router 权重参数）
            tid2eid = self.weight[-1]
            topk = create_operator(f"{self.layer_name}_hash_moe_router", "hash_moe_router",
                                    [self.inputs[1], "input_ids", tid2eid.name],
                                    [topk_weights, topk_ids], attrs=attrs)
        else:
            topk = create_operator(f"{self.layer_name}_moe_topk", "topk",
                                            [self.inputs[1]], [topk_weights, topk_ids], attrs)
                                
        unsqueeze_out = f"{self.inputs[0]}_unsqueeze"
        unsqueeze = create_operator(f"{self.layer_name}_moe_unsqueeze", "unsqueeze",
                                                            [self.inputs[0]], [unsqueeze_out], attrs={"axis":[-2]})
        expand_out = f"{self.inputs[0]}_expand"
        expand = create_operator(f"{self.layer_name}_moe_expand", "expand",
                                                    [unsqueeze_out], [expand_out], attrs={"axis":[-2],"values": [self.topk_per_token]})
        
        # R29：EP dispatch——token a2a 分发至专家所在卡（先于专家选择/计算）
        dsp_out = f"{self.inputs[0]}_dispatched"
        dispatch = self._generate_parallel_comm(f"{self.layer_name}", [expand_out, topk_ids], [dsp_out], self.dispatch_parallel_spec)
        x_in = dsp_out
        if dispatch is None:
            x_in = expand_out
            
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
            gq = create_operator(f"{self.layer_name}_gateup_act", "quant",
                                 [x_in], [gq_out, gq_scale],
                                 {"op_type": "act_quant", "quant_dtype": aq, "group_wise": (w13.quant_block[-1] if w13.quant_block else None)})
            gateup = create_operator(f"{self.layer_name}_moe_gateup", "quant_group_matmul",
                                     [gq_out, gq_scale] + gateup_weights+[topk_ids], [gateup_out], attrs)
        else:
            gateup = create_operator(f"{self.layer_name}_moe_gateup", "group_matmul",
                                     [x_in] + gateup_weights+[topk_ids], [gateup_out], attrs)
        gateup.attrs["weight_dtype"] = w13.dtype
        gateup.attrs["weight_dims"] = list(w13.dims)
        gateup.attrs["hidden_out"] = 2 * self.intermediate
        # gateup.attrs["num_experts_per_card"] = self.parallel.out_per_card or self.num_experts
        gateup.attrs["op_type"] = "moe_gateup"
        act_out = f"{self.name}_moe_activation_output"
        act = create_operator(f"{self.layer_name}_moe_activation", "silu_mul",
                              [gateup_out], [act_out], {})
        down_out = f"{self.name}_moe_down_output"
        if aq:
            dq_out, dq_scale = f"{self.name}_down_x_quant", f"{self.name}_down_x_scale"
            dq = create_operator(f"{self.layer_name}_down_act", "quant",
                                 [act_out], [dq_out, dq_scale],
                                 {"op_type": "act_quant", "quant_dtype": aq, "group_wise": (w2.quant_block[-1] if w2.quant_block else None)})
            down = create_operator(f"{self.layer_name}_moe_down", "quant_group_matmul",
                                   [dq_out, dq_scale] + down_weights+[topk_ids], [down_out], attrs)
        else:
            down = create_operator(f"{self.layer_name}_moe_down", "group_matmul",
                                   [act_out] + down_weights+[topk_ids], [down_out], attrs)
        down.attrs["weight_dtype"] = w2.dtype
        down.attrs["weight_dims"] = list(w2.dims)
        down.attrs["hidden_out"] = w2.dims[2]
        # down.attrs["num_experts_per_card"] = self.parallel.out_per_card or self.num_experts
        down.attrs["op_type"] = "moe_down"
        
        # tp_size > 1:
        tp_out = f"{self.name}_allreduce"
        allreduce = self._generate_parallel_comm(f"{self.layer_name}", [down_out], [tp_out], self.tp_parallel_spec)
        if allreduce is None:
            tp_out = down_out
        
        # R29：EP dispatch——token a2a 分发至专家所在卡（先于专家选择/计算）
        cmb_out = f"{self.name}_combined"
        combine = self._generate_parallel_comm(f"{self.layer_name}", [tp_out, topk_ids], [cmb_out], self.combined_parallel_spec)
        if combine is None:
            cmb_out = tp_out
        moe_reduce = create_operator(f"{self.layer_name}_moe_reduce", "moe_reduce",
                                [cmb_out, topk_weights], list(self.outputs), {"axis":[-2]})
        if aq:
            ops = [topk, unsqueeze, expand, gq, gateup, act, dq, down, moe_reduce]
        else:
            ops = [topk, unsqueeze, expand, gateup, act, down, moe_reduce]
        if dispatch is not None:
            ops.insert(3, dispatch)
        if allreduce is not None:
            ops.insert(-1, allreduce)
        if combine is not None:
            ops.insert(-1, combine)
        return ops
    

def _layers_dtype(meta) -> str:
    """generic 层权重 dtype：layer_dtypes(mlp) > quant.method（fp8 模型 → fp8）。"""
    return resolve_component_dtype(meta, "layers", meta.quant.method)


def _wq(meta, name: str, dims, kind: str) -> WeightSpec:
    """generic builder 权重：dtype 解析 + scale 绑定（R25，随 weight 管理）。"""
    w = WeightSpec(name=name, dims=list(dims), dtype=_layers_dtype(meta), kind=kind)
    w.bind_scale(meta.quant)
    return w


def _qkv_layer(meta, parallel, li, expand, p):
    """构造 QKV 融合投影层：输出维 = (n_h + 2·n_kv_h)·hd，TP 按 head 粒度切分。"""
    h = meta.hidden_size
    n_out = meta.num_attention_heads + 2 * meta.num_key_value_heads
    qkv_dim = n_out * meta.head_dim
    return QKVColumnParallelLinearLayer(f"layer{li}_qkv" if expand else "layer0_qkv",
                       [p("x_pre")], [p("qkv")], op_type="qkv_proj",
                       weight=_wq(meta, f"layer{li}_qkv.weight", [qkv_dim, h], "layers"),
                       parallel=parallel,
                       attrs_extra={"num_attention_heads":meta.num_attention_heads,
                                    "num_key_value_heads":meta.num_key_value_heads,
                                    "head_dim":meta.head_dim
                                    })


# 命名契约（折叠 vs 展开，与 dump_dot/infershape/builder 断言兼容）：
#   折叠(expand=False)：stream 名不带后缀（x_embed, x_pre, qkv, qkv_rot, ctx,
#       attn_out, y_attn, x_post, up_gate, act, mlp_out, y_mlp），layer 名 "layer0"，
#       attrs["num_layers"]=L。
#   展开(expand=True)：每个 li 独立 DecodeLayerSpec，stream 名带 "_l{li}"
#      （x_pre_l{li}, qkv_l{li}, ..., y_mlp_l{li}），layer 名 f"layer{li}"。
def _stream(spec_name: str, li: int, expand: bool) -> str:
    return f"{spec_name}_l{li}" if expand else spec_name


@register_layer("dense")
def _dense_decode_layer(meta: ModelMeta, parallel: "ParallelConfig", li: int, expand: bool) -> DecodeLayerSpec:
    """generic dense 解码层 builder：norm → qkv → rope → attn → o_proj →
    norm → gateup → silu_mul → down，MLP 走 TP 列/行并行对。"""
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
        _qkv_layer(meta, parallel, li, expand, p),
        _KernelLayer(f"layer{li}_qkv_split", "split",
                                         [p("qkv")], [p("q"), p("k"), p("v")],
                                         attrs={"axis":-1, "split_ratio":[meta.num_attention_heads/meta.num_key_value_heads, 1,1]}),
        RopeLayer(f"layer{li}_rotary" if expand else "layer0_rotary",
                  [inp_pos, p("q"), p("k")], [p("q_o"), p("k_o")], head_dim=meta.head_dim, max_position_embeddings=mpe, rotary_dim=qk_rope_head_dim),
        AttentionLayer(f"layer{li}_attn" if expand else "layer0_attn",
                       [p("q_o"), p("k_o"), p("v")], [p("ctx")],
                       impl="sdpa", num_heads=meta.num_attention_heads,
                       num_kv_heads=meta.num_key_value_heads, head_dim=meta.head_dim,
                       parallel=parallel),
        RowParallelLinearLayer(f"layer{li}_o" if expand else "layer0_o_proj",
                    [p("ctx")], [p("attn_out")], op_type="o_proj",
                    weight=_wq(meta, f"layer{li}_o.weight", [h, meta.num_attention_heads * meta.head_dim], "layers"),
                    parallel=parallel),
        NormLayer(f"layer{li}_norm_post" if expand else "layer0_norm_post",
                  [p("attn_out"), p("x_pre") if li == 0 else p("x_pre_residual")], [p("x_post"), p("y_attn_residual")], hidden=h),
        ColumnParallelLinearLayer(f"layer{li}_gateup" if expand else "layer0_gate_up",
                            [p("x_post")], [p("gateup_out")], op_type="gateup_proj",
                            weight=_wq(meta, f"layer{li}_gateup.weight", [ih*2, h], "layers"),
                            parallel=parallel),
        _KernelLayer(f"layer{li}_activation", "silu_mul",
                                 [p("gateup_out")], [p("act")],
                                 attrs={}),
        RowParallelLinearLayer(f"layer{li}_down" if expand else "layer0_down",
                    [p("act")], [p("y_mlp")], op_type="down_proj",
                    weight=_wq(meta, f"layer{li}_down.weight", [h, ih], "layers"),
                    parallel=parallel),
    ]
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0", depth=li,
                         layer_type="dense", num_layers=1 if expand else meta.num_hidden_layers)
    for l in layers:
        dl.add(l)
    return dl


@register_layer("moe")
def _moe_decode_layer(meta: ModelMeta, parallel: "ParallelConfig", li: int, expand: bool) -> DecodeLayerSpec:
    """generic MoE 解码层 builder：dense 段同 _dense_decode_layer，FFN 段替换为
    router（Replicate）+ MixtureOfExpertsLayer；fused=True 时 shared 并入 w13/w2。"""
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
        _qkv_layer(meta, parallel, li, expand, p),
        _KernelLayer(f"layer{li}_qkv_split", "split",
                                            [p("qkv")], [p("q"), p("k"), p("v")],
                                            attrs={"axis":-1, "split_ratio":[meta.num_attention_heads/meta.num_key_value_heads, 1,1]}),
        
        RopeLayer(f"layer{li}_rotary" if expand else "layer0_rotary",
                    [inp_pos, p("q"), p("k")], [p("q_o"), p("k_o")], head_dim=meta.head_dim, max_position_embeddings=mpe, rotary_dim=qk_rope_head_dim),
        AttentionLayer(f"layer{li}_attn" if expand else "layer0_attn",
                        [p("q_o"), p("k_o"), p("v")], [p("ctx")],
                        impl="sdpa", num_heads=meta.num_attention_heads,
                        num_kv_heads=meta.num_key_value_heads, head_dim=meta.head_dim,
                        parallel=parallel),
        RowParallelLinearLayer(f"layer{li}_o" if expand else "layer0_o_proj",
                    [p("ctx")], [p("attn_out")], op_type="o_proj",
                    weight=_wq(meta, f"layer{li}_o.weight", [h, meta.num_attention_heads * meta.head_dim], kind="layers"),
                    parallel=parallel),
        NormLayer(f"layer{li}_norm_post" if expand else "layer0_norm_post",
                    [p("attn_out"), p("x_pre") if li == 0 else p("x_pre_residual")], [p("x_post"), p("y_attn_residual")], hidden=h),
        ReplicateLinearLayer(f"layer{li}_moe_router" if expand else "layer0_moe_router",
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
                              parallel=parallel,
                              fused=True,
                              weight_kind="layers"),
    ]
    dl = DecodeLayerSpec(name=f"layer{li}" if expand else "layer0", depth=li,
                         layer_type="moe", num_layers=1 if expand else meta.num_hidden_layers)
    for l in layers:
        dl.add(l)
    return dl



    
