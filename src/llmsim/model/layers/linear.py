"""复制、列并行、行并行和 QKV 融合投影。"""
import math

from ..operators import OperatorSpec, create_operator
from .core import LayerSpec, ParallelSpec, WeightSpec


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
        self._shard_weights(self.parallel_spec)

    def op_specs(self) -> list[OperatorSpec]:
        """线性层展开：普通 matmul 或（量化权重时）QuantOp+quant_matmul，
        末尾按 ParallelSpec 追加通信算子；权重 dims/dtype 写入 attrs 供 infer 取数。"""
        ops = super().op_specs()
        ws = list(self._weights())
        if ws:
            ops[0].attrs["weight_dims"] = list(ws[0].dims)
            ops[0].attrs["weight_dtype"] = ws[0].dtype
        aq = self._activation_dtype(self.act_quant)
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
                 bias=None, parallel=None, attrs_extra=None, act_quant=None,
                 attention_projection=False):
        width = (parallel.attention_tp_size if attention_projection else parallel.tp_size) if parallel else 1
        parallel_spec = ParallelSpec(mode="column", axis=0, communication_ops_type=None, world_size=width)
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
        width = parallel.attention_tp_size if parallel else 1
        parallel_spec = ParallelSpec(mode="column", axis=0, communication_ops_type=None, world_size=width)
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

        # TP 超过 KV 头数时每卡保留一份完整 KV 头，而不是切分单个 head。
        if n_h % tp_size or (n_kv_h % tp_size and tp_size % n_kv_h):
            raise ValueError(f'incompatible heads: Q={n_h}, KV={n_kv_h}, TP={tp_size}')

        split_dim = (n_h // tp_size + 2 * math.ceil(n_kv_h / tp_size)) * hd
        for w in self.weight:
            if not isinstance(w, WeightSpec):
                continue
            assert (n_h + 2 * n_kv_h) * hd == w.dims[axis]
            w.dims[axis] = split_dim
            if w.scale_dims is not None:
                w.scale_dims[axis] = math.ceil(split_dim / (w.quant_block or [1])[axis])


class RowParallelLinearLayer(BaseLinearLayer):
    """行并行（按输入维 axis=1 切权重），部分和需 allreduce 合并。"""

    def __init__(self, name, inputs=None, outputs=None, *, op_type="", weight=None,
                 bias=None, parallel=None, attrs_extra=None, act_quant=None,
                 attention_projection=False):
        width = (parallel.attention_tp_size if attention_projection else parallel.tp_size) if parallel else 1
        parallel_spec = ParallelSpec(mode="row", axis=1, communication_ops_type="allreduce", world_size=width)
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         op_type=op_type,
                         weight=weight,
                         bias=bias,
                         parallel=parallel,
                         attrs_extra=attrs_extra,
                         act_quant=act_quant,
                         parallel_spec=parallel_spec
                         )
