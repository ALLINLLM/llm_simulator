"""层的公共规格、权重分片、单算子层和归一化层。"""
import copy
import math
from dataclasses import dataclass, field

from ..metadata.dtypes import ACTIVATION_QUANT_DTYPES, BLOCKED_DTYPES, DTYPE_BYTES
from ..operators import OperatorSpec, create_operator
from ..structure.parallel import ParallelConfig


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
    scale_dtype: str | None = None        # 运行时权重 scale dtype，独立于 checkpoint 打包格式
    quant_block: list[int] | None = None
    shard_axis: int | None = None         # R29：并行权重切分维（column/experts→0，row→1）

    full_params: int | None = field(init=False, default=None)

    def __post_init__(self):
        # 切分会原地修改 dims。全模型参数不能用本地尺寸乘 TP 还原（复制、补齐）。
        if self.params or None not in self.dims:
            self.full_params = self.flat_params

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
        """绑定运行时 scale 精度；已知块大小时再推导各维的块数。"""
        if quant is None or self.dtype not in BLOCKED_DTYPES or len(self.dims) < 2:
            return
        if not quant.block:
            # 未声明量化粒度时仍能确定 FP8 GEMM 的 scale 精度，不虚构形状。
            if self.dtype.startswith('fp8'):
                self.scale_dtype = quant.scale_dtype_for(self.dtype)
            return
        b0, b1 = quant.block
        self.quant_block = quant.block
        self.scale_dims = [*self.dims[:-2],
                           math.ceil(self.dims[-2] / b0), math.ceil(self.dims[-1] / b1)]
        self.scale_dtype = quant.scale_dtype_for(self.dtype)

    def shard(self, axis: int, width: int) -> None:
        """按同一轴切分权重和块 Scale；full_params 保留切分前口径。"""
        if width > 1 and axis < len(self.dims):
            self.dims[axis] = math.ceil(self.dims[axis] / width)
            if self.scale_dims is not None:
                self.scale_dims[axis] = math.ceil(self.scale_dims[axis] / width)


@dataclass
class ParallelSpec:
    """层内并行切分描述：切分模式/轴/world_size 及切分引入的通信算子类型。

    communication_ops_type 非 None 且 world_size>1 时，op_specs 会在计算算子后
    追加对应通信算子（allreduce/allgather/dispatch/combine…）。"""
    mode: str = None                     # column | row | kv_heads | experts | None
    axis: int = 0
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

    def for_phase(self, *, prefill, parallel):
        """默认共享阶段无关的层和已切分权重。"""
        return self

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

    def _weights(self):
        weights = self.weight if isinstance(self.weight, list) else [self.weight]
        return (w for w in weights if isinstance(w, WeightSpec))

    def _shard_weights(self, spec):
        if spec is None:
            return
        if spec.axis < 0:
            raise ValueError('权重切分轴必须为非负数')
        for weight in self._weights():
            weight.shard(spec.axis, spec.world_size)

    def _activation_dtype(self, override):
        """显式指定优先；否则由第一个有效权重决定是否插入在线量化。"""
        if override is not None:
            return override
        weight = next(self._weights(), None)
        return weight.dtype if weight and weight.dtype in ACTIVATION_QUANT_DTYPES else ''

    def _mark_weight_shard(self) -> None:
        """R29：按 ParallelSpec 标注权重切分维（column/experts→0，row→1）。"""
        spec = self.parallel_spec
        mode = getattr(spec, "mode", None) if spec is not None else None
        for w in self._weights():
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
    stream_outputs: list[str] = field(default_factory=list)

    def for_phase(self, *, prefill, parallel):
        block = copy.copy(self)
        block.sub_layers = [layer.for_phase(prefill=prefill, parallel=parallel) for layer in self.sub_layers]
        return block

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


def _stream(spec_name: str, li: int, expand: bool) -> str:
    return f"{spec_name}_l{li}" if expand else spec_name
