"""PP 的层分配、阶段命名与点对点边。时间调度由 sim.pipeline 消费。"""


def partition_stages(spec, pp_size: int, expand: bool = False) -> None:
    """R29：PP 阶段边界通信——按逻辑层数均分 stage（折叠 spec 按层拆分），
    stage 末层追加 send、下一 stage 首层前置 receive。"""
    import copy

    from ..core import _KernelLayer
    dls = spec.decode_layers
    total = sum(dl.num_layers for dl in dls)
    if total < pp_size or pp_size < 1:
        return
    # 前 remainder 个 stage 各多一层。固定 ceil 会在 28 层 / 8 段时只生成 7 段。
    base, remainder = divmod(total, pp_size)
    new_dls: list = []
    stages: list[list] = []
    cur: list = []
    cur_layers = 0
    for dl in dls:
        remaining = dl.num_layers
        while remaining > 0:
            per = base + int(len(stages) < remainder)
            take = min(remaining, per - cur_layers)
            if take == dl.num_layers and not cur:
                piece = dl
            else:
                piece = copy.deepcopy(dl)
                piece.num_layers = take
            for layer in piece.sub_layers:
                layer.layer_name = f'stage{len(stages)}_{layer.layer_name}'
            new_dls.append(piece)
            cur.append(piece)
            cur_layers += take
            remaining -= take
            if cur_layers == per and len(stages) < pp_size - 1:
                stages.append(cur)
                cur, cur_layers = [], 0
    if cur:
        stages.append(cur)
    spec.decode_layers = new_dls
    for si in range(len(stages) - 1):
        stage_last, stage_first = stages[si][-1], stages[si + 1][0]
        if not stage_last.sub_layers or not stage_first.sub_layers:
            continue
        # 折叠模板在下一段复用的是模板入口名，发送端必须取本段真实出口。
        targets = stage_first.sub_layers[0].activate_inputs
        stream = (stage_last.stream_outputs or stage_last.sub_layers[-1].outputs)[:len(targets)]
        if len(stream) != len(targets):
            raise ValueError(f'PP stage {si} 的层输出与下一段入口数量不匹配')
        stream_tmp = [f"stage{si}_{o}_send_out" for o in stream]
        # 边界只传一次，不继承所在折叠层的复制次数。接收端属于下一 stage。
        stage_last.add(_KernelLayer(f"pp_send_stage{si}", "send", stream, stream_tmp,
                                    attrs={"pp_stage": si, "num_layers": 1}))
        stage_first.sub_layers.insert(0, _KernelLayer(
            f"pp_receive_stage{si + 1}", "receive", stream_tmp, targets,
            attrs={"pp_stage": si + 1, "num_layers": 1}))


def bind_stage_tensors(groups):
    """每次写入产生独立激活；保留权重名，跨段只通过 Send/Receive 传递。"""
    names = {}
    stage = 0
    for group in groups:
        for op in group:
            stage = op.attrs.get('pp_stage', stage)
            op.inputs = [names.get(name, name) for name in op.inputs]
            for i, name in enumerate(op.outputs):
                if name in names:
                    op.outputs[i] = f'stage{stage}_{name}'
                names[name] = op.outputs[i]
            if 'expert_source' in op.attrs:
                source = op.attrs['expert_source']
                op.attrs['expert_source'] = names.get(source, source)
        yield group


def analytic_pipeline_bytes(meta, par, step):
    """无图模型按每个边界一条 BF16 隐状态流近似，发送与接收只计一次。"""
    from ...operators.communication_operator import SendOp
    seq = par.local_query_length(step.width) if step.prefill else step.width
    shape = [[step.batch, seq, meta.hidden_size]]
    send = SendOp('analytic', 'send', ['hidden'], ['payload'])
    return (par.pp_size - 1) * send.infer_traffic(shape, ['bf16'], shape, ['bf16'])
