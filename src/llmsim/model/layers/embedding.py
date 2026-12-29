"""沿词表维切分的输入 Embedding 与输出 LM Head。"""
from ..operators import OperatorSpec, create_operator
from .core import LayerSpec, ParallelSpec
from .linear import BaseLinearLayer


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
        self._shard_weights(self.parallel_spec)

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
