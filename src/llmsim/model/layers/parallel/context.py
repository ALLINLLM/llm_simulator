"""按阶段装配 PCP/DCP：通信和缓存视图进入模型图，不在计时阶段补节点。"""
from copy import deepcopy
from dataclasses import dataclass

from ...operators import AllGatherOp, AllReduceOp, ReduceScatterOp
from ...operators import AttentionOp, create_operator
from ..moe import MixtureOfExpertsLayer


def _layout(op, kind, sources, targets, *, local=False):
    ref = 'x_pos' if local else 'input_ids'
    view = create_operator(f'{op.name}_{kind}', 'io', [*sources, ref], targets,
                           {'op_type': kind, 'num_layers': op.attrs.get('num_layers', 1)})
    if sources[0] == 'input_ids':
        view.attrs['output_dtype'] = 'int64'
    view.layer = op.layer
    return view


def prefill_layout(ops, par, block=None):
    """vLLM 在 embedding 前切分；SGLang 在 embedding 后切分，TP FFN 需要完整行。"""
    vllm = par.framework == 'vllm'
    boundaries = {}
    if not vllm and block is not None:
        # EP 的 dispatch/combine 已经在分发本地 token，不再复制整个 MoE 输入。
        for layer in block.sub_layers:
            tp_moe = isinstance(layer, MixtureOfExpertsLayer) and par.ep_size == 1
            if layer.kernel == 'gateup_proj' or tp_moe:
                boundaries[layer.inputs[0]] = 'ffn_input_layout'
            if layer.kernel == 'down_proj' or tp_moe:
                boundaries[layer.outputs[0]] = 'ffn_output_layout'
    for source in ops:
        # 布局变换会改写 inputs/outputs/attrs；每次展开都使用独立副本，
        # 避免重复 bind Step 时污染阶段模型或下一次执行视图。
        op = deepcopy(source)
        if vllm and op.op_type == 'embedding':
            yield _layout(op, 'context_shard', ['input_ids'], ['local_input_ids'], local=True)
            op.inputs[0] = 'local_input_ids'
        if op.op_type == 'hash_moe_router' and (vllm or par.ep_size > 1):
            if not vllm:
                yield _layout(op, 'context_shard', ['input_ids'], [op.name + '_ids'], local=True)
            op.inputs[1] = 'local_input_ids' if vllm else op.name + '_ids'
        if op.kernel == 'dispatch':
            # 路由索引只覆盖当前 PCP 分片，分发时汇集各片的不同 token。
            op.attrs['pcp_size'] = par.pcp_size
        # 在生产者后插入视图，使量化、残差、索引器以及 PP 边界均使用正确的行数。
        target = op.outputs[0] if op.outputs else None
        kind = boundaries.get(target)
        if not vllm and target == 'x_embed':
            kind = 'context_shard'
        if kind and op.kernel != 'receive':
            local = kind != 'ffn_input_layout'
            op.outputs[0] = target + ('_full' if local else '_local')
            yield op
            yield _layout(op, kind, [op.outputs[0]], [target], local=local)
        else:
            yield op


@dataclass(frozen=True)
class Collective:
    name: str
    operator: type
    payload: tuple
    dtype: str
    group: int
    axis: int
    boundary: str

    def build(self, name, inputs, outputs, layer, repeats):
        return self.operator(name + '_' + self.name, self.operator.kernel, inputs, outputs,
                             {'op_type': self.name, 'world_size': self.group,
                              'communication_ops_axis': self.axis, 'num_layers': repeats,
                              'context_parallel': True, 'output_dtype': self.dtype}, layer=layer)


def collectives(meta, par, step):
    """生成本阶段用到的通信规格。这里只定义布局和连接，字节数由通信算子推导。"""
    prefill, batch, seq = step.prefill, step.batch, step.width
    pcp, dcp = par.pcp_size, par.dcp_size
    if pcp == dcp == 1:
        return
    vllm = par.framework == 'vllm'
    latent, rope = meta.kv_lora_rank, meta.qk_rope_head_dim or 0
    q_dim = latent + rope if latent else meta.head_dim
    out_dim = latent or meta.v_head_dim or meta.head_dim
    kv_width = (q_dim if latent or meta.arch_family in ('deepseek_v4', 'deepseek_v41') else
                2 * max(1, meta.num_key_value_heads // par.attention_tp_size) * meta.head_dim)
    # 权重精度不是缓存写入前的激活精度。模型图默认 BF16。
    act = 'bf16'
    sparse = bool(meta.index_topk and meta.index_head_dim)
    local = par.local_query_length(seq) if prefill else seq

    def collective(cls, name, group, before, axis, dt=act, *, boundary='attention'):
        return Collective(name, cls, before, dt, group, axis, boundary)

    if prefill and pcp > 1:
        if sparse:
            yield collective(AllGatherOp, 'pcp_index_k_gather', pcp,
                           (batch, local, meta.index_head_dim), 1, boundary='mqa_logists')
        if vllm and latent:
            # MLA K 必须先完成 concat(nope, rope)，再对完整 K 做一次 PCP Gather。
            yield collective(AllGatherOp, 'pcp_kv_gather', pcp, (batch, local, q_dim), 1)
        else:
            yield collective(AllGatherOp, 'pcp_kv_gather', pcp, (batch, local, kv_width), 1)

        if not vllm:
            # 只在实际跨 CP 列的 TP FFN 边界触发；EP MoE 已有 dispatch/combine。
            yield collective(AllGatherOp, 'pcp_ffn_gather', pcp, (batch, local, meta.hidden_size),
                           1, boundary='ffn_input_layout')

    # DCP 只属于稳态 Decode；Prefill 的查询行由 PCP 负责，不能再插入
    # dcp_index_*、dcp_cache_kv_gather 或 dcp_history_kv_gather。
    if not prefill and dcp > 1 and sparse and vllm:
        # 每个候选打包为两个 FP32 槽位（score, global_id）。
        yield collective(AllGatherOp, 'dcp_topk_gather', dcp,
                       (batch * local, meta.index_topk, 2), 1, 'fp32', boundary='indexer_topk')
    if not prefill and dcp > 1:
        attn_heads = par.attention_heads_for(meta.num_attention_heads, prefill=False)
        if par.dcp_tp_group_size > 1:
            proj_heads = meta.num_attention_heads // par.attention_tp_size
            yield collective(AllGatherOp, 'dcp_q_gather', par.dcp_tp_group_size,
                           (batch, local, proj_heads * q_dim), 2, boundary='attention_input_layout')
        yield collective(AllGatherOp, 'dcp_lse_gather', dcp,
                       (batch * local, attn_heads), 0, 'fp32', boundary='attention_output')
        # vLLM ag_rs：有 PCP 时在整个 DCP 组 AllReduce，额外的头只需本地切片。
        cls, name = (AllReduceOp, 'dcp_output_merge') if pcp > 1 else (ReduceScatterOp, 'dcp_output_scatter')
        yield collective(cls, name, dcp, (batch, local, attn_heads * out_dim), 2, boundary='attention_output')

    if pcp > 1 and (prefill or vllm):
        # vLLM MRV2 的 restore_for_sampling 也处理复制的 decode 行；仅最后一个 PP stage。
        yield collective(AllGatherOp, 'pcp_hidden_gather', pcp,
                       (batch, local, meta.hidden_size), 1, boundary='index_array')


def _view(op, kind, inputs, outputs, **attrs):
    return create_operator(op.name + '_' + outputs[0], 'io', inputs, outputs,
                           dict(op_type=kind, num_layers=op.attrs.get('num_layers', 1), **attrs),
                           layer=op.layer)


def _gather_payloads(op, specs, sources):
    """收集当前片；DCP/Top-K 的打包仍由 context_payload 表示。"""
    results, current = [], []
    for spec in specs:
        name = f'{op.name}_{spec.name}'
        payload = sources
        if current and spec.name.startswith('dcp_'):
            payload = current

        if spec.name.startswith('pcp_'):
            # PCP gather 直接消费生产者输出。context_payload 只用于 DCP/TopK
            # 的打包或形状转换，不能伪造一个 PCP 前置算子。
            full = name + '_full'
            yield spec.build(op.name, payload, [full], op.layer,
                             op.attrs.get('num_layers', 1))
            results.append(full)
            current.append(full)
            continue

        packed = _view(op, 'context_payload', payload, [name + '_local'],
                       payload_shape=spec.payload, output_dtype=spec.dtype)
        yield packed
        results.append(name + '_full')
        yield spec.build(op.name, packed.outputs, results[-1:], op.layer, op.attrs.get('num_layers', 1))
    return results


def execution_layout(ops, par, step, boundaries):
    """连接缓存、索引、采样和 Attention 边界。只修改本轮 Layer 展开的算子。"""
    attention_output = boundaries.get('attention_output')
    scatter = attention_output and par.pcp_size == 1
    # 按张量名绑定出边，不假定布局节点恰好是下一项。
    restores = {op.inputs[0]: op.outputs[0] for op in ops
                if scatter and op.op_type == 'attention_output_layout'}
    for source in ops:
        # execution_layout 也会替换 Attention/FFN 输入；不能重复修改原始层算子。
        op = deepcopy(source)
        times = op.attrs.get('num_layers', 1)
        if op.op_type == 'attention_input_layout' and 'attention_input_layout' in boundaries:
            gather, = boundaries['attention_input_layout']
            yield gather.build(op.name, op.inputs, op.outputs, op.layer, times)
            continue
        if op.op_type == 'attention_output_layout' and scatter:
            continue  # ReduceScatter 已将结果还原到投影分片。
        if op.op_type == 'ffn_input_layout' and 'ffn_input_layout' in boundaries:
            gather, = boundaries['ffn_input_layout']
            name = op.inputs[0] + '_gathered'
            yield gather.build(op.name, op.inputs[:1], [name], op.layer, times)
            op.inputs[0] = name
        if op.op_type == 'index_array' and op.layer == 'lm_head' and 'index_array' in boundaries:
            gather, = boundaries['index_array']
            name = op.inputs[0] + '_full'
            edge = gather.build(op.name, op.inputs[:1], [name], op.layer, times)
            edge.attrs['valid_length'] = step.width
            yield edge
            op.inputs[0] = name
        if op.op_type == 'indexer_topk' and 'indexer_topk' in boundaries:
            targets = op.outputs
            op.outputs = [n + '_local' for n in targets]
            yield op
            gathered = yield from _gather_payloads(op, boundaries['indexer_topk'], op.outputs)
            yield _view(op, 'context_topk_merge', op.outputs + gathered, targets)
            continue
        if not isinstance(op, AttentionOp):
            yield op
            continue

        # 仅改变缓存输入；索引器的逐查询权重不属于 V。KV 是本阶段可见的长度。
        length = step.kv
        if op.kernel == 'mqa_logists' and step.prefill and 'indexer_topk' in boundaries:
            length = par.kv_rows(length)
        specs = boundaries.get(op.kernel, ())
        if specs or length != step.width or (step.prefill and par.pcp_size > 1):
            indices = op.cache_indices()
            names = list(dict.fromkeys(op.inputs[j] for j in indices))
            gathered = yield from _gather_payloads(op, specs, names)
            cache = {name: f'{name}_full_kv' for name in names}
            # Layout restore consumes only the gathered full-cache tensors when
            # communication exists; local producer tensors are not duplicate inputs.
            layout_inputs = gathered or names
            if op.attrs.get('cache_k_only'):
                # MLA 的 V 不是独立通信输入，但 Attention 仍需要一个与全长
                # KV 对齐的 V 视图；由同一个 zero-cost layout 产生第二个输出。
                value_name = op.inputs[2]
                # MLA/sparse MLA 常把 K 和原始 V 复用同一个 latent 张量名；
                # Layout 仍需产生两个不同的全量视图，避免 K 输出被 V 输出覆盖。
                value_full = (f'{op.name}_value_full_kv'
                              if value_name == names[0] else f'{value_name}_full_kv')
                value_dim = op.attrs.get('cache_value_dim')
                outputs = [cache[names[0]], value_full]
                yield _view(
                    op,
                    'context_kv_layout',
                    layout_inputs,
                    outputs,
                    kv_length=length,
                    value_shape=[step.batch, length, value_dim],
                )
                op.inputs[1] = outputs[0]
                op.inputs[2] = outputs[1]
            else:
                outputs = [cache[name] for name in names]
                yield _view(op, 'context_kv_layout', layout_inputs, outputs,
                            kv_length=length)
                for j in indices:
                    op.inputs[j] = cache[op.inputs[j]]
        if op.kernel != 'attention' or not attention_output:
            yield op
            continue

        # Attention 的局部结果与 LSE 是两条数据边；归约只传主激活，不重复传 LSE。
        lse, merge = attention_output
        target = op.outputs[0]
        if scatter:
            if target not in restores:
                raise ValueError(f'{op.name} 缺少 DCP 输出到投影的布局边')
            target = restores[target]
        partial = op.outputs[0] + '_partial'
        op.outputs = [partial, partial + '_lse']
        op.attrs['lse_shape'] = lse.payload
        yield op
        yield lse.build(op.name, op.outputs[1:], [partial + '_full_lse'], op.layer, times)
        yield merge.build(op.name, [partial, partial + '_full_lse'], [target], op.layer, times)


def analytic_collectives(meta, par, step):
    """解析模型不展开层，按相同的层边界规则给出通信算子及其输入。"""
    for spec in collectives(meta, par, step):
        layers = meta.num_hidden_layers
        if spec.boundary == 'index_array':
            layers = 1
        elif spec.boundary == 'ffn_input_layout' and par.ep_enabled and meta.is_moe:
            layers = min(layers, meta.first_k_dense_replace or 0)
        op = spec.build('analytic', ['x'], ['y'], None, layers)
        yield op, [list(spec.payload)], [spec.dtype], layers
