"""MoE 专家权重、路由与两次分组矩阵乘的层内连接。"""
from ..operators import OperatorSpec, create_operator
from .core import LayerSpec, ParallelSpec, WeightSpec


class MixtureOfExpertsLayer(LayerSpec):
    """路由与共享专家按权重轴存储，EP 分发任务，TP 切分中间维度。"""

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
        # 融合模式下共享专家常驻在相同的专家轴上，但不参加随机 TopK。
        w13 = WeightSpec(name=f"{name}.w13.weight",
                         dims=[num_experts+shared_experts, hidden_size, 2 * intermediate],
                         dtype=dtype, kind=weight_kind)
        w13.active_params = (num_experts_per_tok+shared_experts) * hidden_size * 2 * intermediate
        w2 = WeightSpec(name=f"{name}.w2.weight",
                        dims=[num_experts+shared_experts, intermediate, hidden_size],
                        dtype=dtype, kind=weight_kind)
        w2.active_params = (num_experts_per_tok+shared_experts) * intermediate * hidden_size
        weights = [w13, w2]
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
        self.act_quant = act_quant
        if self.mlp_type == "hash_moe":
            tid2eid = WeightSpec(name=f"{name}.tid2eid.weight",
                                dims=[vocab_size, self.num_experts_per_tok],
                                dtype="int32", kind=weight_kind)
            tid2eid.buffer = True     # token-id→expert 查找表：路由元数据，非参数
            weights.append(tid2eid)
        self.ep_size = parallel.ep_size if parallel is not None else 1
        # CP 不是额外的 FFN 张量切分轴；全组 EP 时专家权重已按专家切分。
        self.tp_size = parallel.tp_size if parallel is not None and self.ep_size == 1 else 1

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
        if self.ep_size > 1:
            self._shard_weights(self.dispatch_parallel_spec)
        elif self.tp_size > 1:
            # W13 列并行，W2 行并行，查表缓冲区不参与中间维切分。
            for weight, axis in zip(self.weight[:2], (2, 1)):
                weight.shard(axis, self.tp_size)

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

    def _projection(self, name, x, out, weight, hidden_out, ids, source):
        """GateUp 和 Down 共享输入顺序、量化方式以及同一份路由负载。"""
        quant = self._activation_dtype(self.act_quant)
        ops = []
        inputs = [x, weight.name, ids]
        if quant:
            q, scale = f'{self.name}_{name}_x_quant', f'{self.name}_{name}_x_scale'
            ops.append(create_operator(f'{self.layer_name}_{name}_act', 'quant', [x], [q, scale], {
                'op_type': 'act_quant', 'quant_dtype': quant,
                'group_wise': weight.quant_block[-1] if weight.quant_block else None,
            }))
            inputs = [q, scale, weight.name, weight.name + '_scale', ids]
        attrs = dict(self.attrs_extra, op_type='moe_' + name, weight_dtype=weight.dtype,
                     weight_dims=list(weight.dims), hidden_out=hidden_out, expert_source=source)
        if quant:
            attrs['weight_scale_expert_axis'] = 0 if weight.scale_dims and len(weight.scale_dims) == 3 else None
        kernel = 'quant_group_matmul' if quant else 'group_matmul'
        ops.append(create_operator(f'{self.layer_name}_moe_{name}', kernel, inputs, [out], attrs))
        return ops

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

        # EP 分发路由完成后的任务；无 EP 时由 TopK 本身产生负载统计。
        dsp_out = f"{self.inputs[0]}_dispatched"
        dispatch = self._generate_parallel_comm(f"{self.layer_name}", [expand_out, topk_ids], [dsp_out], self.dispatch_parallel_spec)
        x_in = dsp_out if dispatch else expand_out
        source = dispatch or topk
        load_tensor = dsp_out if dispatch else topk_ids
        source.attrs.update(expert_source=load_tensor, num_experts=self.num_experts,
                            num_experts_per_tok=self.num_experts_per_tok,
                            num_shared_experts=self.shared_experts, fused=self.fused,
                            resident_experts=self.weight[0].dims[0])

        ops = [topk, unsqueeze, expand]
        if dispatch is not None:
            ops.append(dispatch)
        w13, w2 = self.weight[:2]
        gateup_out = f'{self.name}_moe_gateup_output'
        act_out = f'{self.name}_moe_activation_output'
        down_out = f'{self.name}_moe_down_output'
        ops.extend(self._projection('gateup', x_in, gateup_out, w13, 2 * self.intermediate, topk_ids, load_tensor))
        ops.append(create_operator(f'{self.layer_name}_moe_activation', 'silu_mul', [gateup_out], [act_out], {}))
        ops.extend(self._projection('down', act_out, down_out, w2, w2.dims[2], topk_ids, load_tensor))

        result = down_out
        if self.tp_size > 1:
            result = f'{self.name}_allreduce'
            ops.append(self._generate_parallel_comm(self.layer_name, [down_out], [result], self.tp_parallel_spec))
        if dispatch is not None:
            combined = f'{self.name}_combined'
            combine = self._generate_parallel_comm(self.layer_name, [result, topk_ids], [combined],
                                                   self.combined_parallel_spec)
            combine.attrs['expert_source'] = load_tensor
            ops.append(combine)
            result = combined
        ops.append(create_operator(f'{self.layer_name}_moe_reduce', 'moe_reduce',
                                   [result, topk_weights], list(self.outputs), {'axis': [-2]}))
        return ops
