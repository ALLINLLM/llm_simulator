"""R29：并行策略（TP/SP/PP/CP/EP/DP）嵌入 layer 类。

- 线性层家族：BaseLinearLayer / ReplicateLinearLayer（不切分）/
  ColumnParallelLinearLayer（输出维 axis=0 切分）/ RowParallelLinearLayer
  （输入维 axis=1 切分）；切分规格由 parallel_spec（ParallelSpec）表达，
  模型级并行（ParallelConfig tp/ep/pp/dp/cp）仍从 parallel= 传入。
- 权重切分：WeightSpec.shard_axis 由层按 ParallelSpec 标注（column→axis or 0，
  row→axis or 1，experts→0）；SP 复用 TP 组并按本步布局生成 RS/AG，DP 分摊请求，
  CP(pcp/dcp) 在 compute/memory 层建模（_comm_seconds、KV÷cp）。
- 通信算子集中管理于 communication_operator.py：allreduce/allgather/send/
  receive/dispatch/combine/reducescatter；FLOPs=0，形状由具体通信语义决定。
- 层级插入规则：row 并行输出经 *_communication 中转张量 → allreduce；
  lm_head/embed 的 vocab 维并行 → allgather/allreduce；MoE experts 在
  ep_size>1 时 → dispatch（进）+ combine（出）；PP 阶段边界 → send/receive。
"""
from pathlib import Path

import pytest

from helpers import build_graph
from llmsim.config import FrameworkConfig
from llmsim.model.structure import ParallelConfig
from llmsim.model.layers import (
    BaseLinearLayer, ReplicateLinearLayer, ColumnParallelLinearLayer,
    RowParallelLinearLayer, ParallelLmLayer, VocabEmbeddingLayer, ParallelSpec, WeightSpec,
)
from llmsim.model.metadata import extract_model_meta, ModelMeta
from llmsim.model.models import get_profile


def _comm_ops(g):
    from llmsim.model.operators.base_operator import _ops_dtype_for
    return [o for o in g.operators if _ops_dtype_for(o.ops_dtype) == "communication"]


# ---------------------------------------------------------------------------
# 通信算子集中管理
# ---------------------------------------------------------------------------
def test_comm_operators_centralized():
    from llmsim.model.operators.communication_operator import (
        AllReduceOp, AllGatherOp, SendOp, ReceiveOp, DispatchOp, CombineOp,
        ReduceScatterOp,
    )
    from llmsim.model.operators.base_operator import _op_registry, _ops_dtype_for
    for cls in (AllReduceOp, AllGatherOp, SendOp, ReceiveOp,
                DispatchOp, CombineOp, ReduceScatterOp):
        assert _op_registry.get(cls.kernel) is cls, cls.kernel
        assert _ops_dtype_for(cls.kernel) == "communication"
    import llmsim.model.operators as ops_pkg
    for name in ("AllReduceOp", "AllGatherOp", "DispatchOp", "CombineOp"):
        assert hasattr(ops_pkg, name)


def test_comm_ops_zero_flops_passthrough_shapes():
    from llmsim.model.operators import create_operator
    for kernel in ("allreduce", "allgather", "send", "receive",
                   "dispatch", "combine", "reducescatter"):
        o = create_operator(f"c_{kernel}", kernel, ["x"], ["x"])
        from llmsim.model.operators.base_operator import _ops_dtype_for
        assert _ops_dtype_for(o.ops_dtype) == "communication"
        assert o.infer_shapes([[2, 16, 128]]) == [[2, 16, 128]]
        assert o.infer_flops([[2, 16, 128]]) == 0


@pytest.mark.parametrize('kernel,expected', [
    ('allreduce', 192), ('allgather', 384), ('reducescatter', 96),
    ('dispatch', 96), ('combine', 96), ('send', 128), ('receive', 128),
])
def test_per_rank_traffic(kernel, expected):
    from llmsim.model.operators import create_operator
    op = create_operator('edge', kernel, attrs={'world_size': 4})
    shapes, types = [[1, 8, 8]], ['bf16']  # 128 B
    if kernel in ('dispatch', 'combine'):
        # 8 tokens × 4 专家 / 4 卡；两个方向均发送 8 对中的 3/4，不发送路由索引。
        shapes = [[1, 8, 4, 8] if kernel == 'dispatch' else [8, 8], [1, 8, 4]]
        types.append('int32')
    assert op.infer_traffic(shapes, types, op.infer_shapes(shapes), ['bf16']) == expected
    if kernel not in ('send', 'receive'):
        op.attrs['world_size'] = 1
        assert op.infer_traffic(shapes, types, op.infer_shapes(shapes), ['bf16']) == 0


def test_pp_both_endpoints_account_for_all_tensors():
    from llmsim.model.operators import create_operator
    shapes, types = [[2, 16], [2, 8]], ['fp8', 'fp32']
    for kernel in ('send', 'receive'):
        op = create_operator('boundary', kernel)
        assert op.infer_traffic(shapes, types, shapes, types) == 96
        assert op.infer_memory(shapes, types, shapes, types) == 96


# ---------------------------------------------------------------------------
# 权重切分标注（嵌入 layer）
# ---------------------------------------------------------------------------
def _dense_meta():
    return ModelMeta(architecture="LlamaForCausalLM", model_type="llama",
                     num_hidden_layers=1, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=8, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)


def test_weight_shard_axis_marked_by_layer():
    qkv = ColumnParallelLinearLayer("l0_qkv", ["x"], ["qkv"], op_type="qkv_proj",
                                    weight=WeightSpec("w_qkv", [192, 128]))
    assert qkv.weight[0].shard_axis == 0               # column → axis or 0
    oproj = RowParallelLinearLayer("l0_o", ["c"], ["attn_out"], op_type="o_proj",
                                   weight=WeightSpec("w_o", [128, 128]))
    assert oproj.weight[0].shard_axis == 1             # row → axis or 1
    rep = ReplicateLinearLayer("router", ["x"], ["r"], op_type="matmul",
                               weight=WeightSpec("w_r", [8, 128]))
    assert rep.weight[0].shard_axis is None            # 复制权重无切分


def test_shard_axis_survives_tp_split():
    """TP>1 时 shard_axis 标注与权重单卡 dims 切分同时生效。"""
    qkv = ColumnParallelLinearLayer("l0_qkv", ["x"], ["qkv"], op_type="qkv_proj",
                                    weight=WeightSpec("w_qkv", [192, 128]),
                                    parallel=ParallelConfig(tp_size=2))
    assert qkv.weight[0].shard_axis == 0
    assert qkv.weight[0].dims == [96, 128]             # 输出维 ÷ tp
    oproj = RowParallelLinearLayer("l0_o", ["c"], ["attn_out"], op_type="o_proj",
                                   weight=WeightSpec("w_o", [128, 128]),
                                   parallel=ParallelConfig(tp_size=2))
    assert oproj.weight[0].shard_axis == 1
    assert oproj.weight[0].dims == [128, 64]           # 输入维 ÷ tp


# ---------------------------------------------------------------------------
# 层级通信算子插入
# ---------------------------------------------------------------------------
def test_row_parallel_appends_allreduce():
    oproj = RowParallelLinearLayer("l0_o", ["c"], ["attn_out"], op_type="o_proj",
                                   weight=WeightSpec("w_o", [128, 128]),
                                   parallel=ParallelConfig(tp_size=2))
    ops = oproj.op_specs()
    assert ops[0].op_type == "o_proj"
    ar = ops[-1]
    assert ar.kernel == "allreduce"
    from llmsim.model.operators.base_operator import _ops_dtype_for
    assert _ops_dtype_for(ar.ops_dtype) == "communication"
    # row 并行输出经 *_communication 中转张量，allreduce 后还原层输出名
    assert ops[0].outputs == ["attn_out_communication"]
    assert ar.inputs == ["attn_out_communication"] and ar.outputs == ["attn_out"]
    # column 并行（消费方为切分的 attention）不插
    qkv = ColumnParallelLinearLayer("l0_qkv", ["x"], ["qkv"], op_type="qkv_proj",
                                    weight=WeightSpec("w_qkv", [192, 128]),
                                    parallel=ParallelConfig(tp_size=2))
    assert all(o.kernel != "allreduce" for o in qkv.op_specs())


def test_lm_head_column_appends_allgather():
    lm = ParallelLmLayer("lm_head", ["y_n"], ["logits"],
                         weight=WeightSpec("w_lm", [1000, 128]),
                         parallel=ParallelConfig(tp_size=2))
    ops = lm.op_specs()
    assert [o.kernel for o in ops] == ["io", "matmul", "allgather"]
    assert ops[-1].inputs == ["logits_communication"] and ops[-1].outputs == ["logits"]


def test_embedding_vocab_parallel_appends_allreduce():
    emb = VocabEmbeddingLayer("embed", ["input_ids"], ["x_embed"],
                              weight=WeightSpec("w_emb", [1000, 128]),
                              parallel=ParallelConfig(tp_size=2))
    ops = emb.op_specs()
    assert ops[0].op_type == "embedding"
    assert ops[-1].kernel == "allreduce"


def test_moe_experts_dispatch_combine():
    """ep_size>1：MoE experts 前插 dispatch、后插 combine（token a2a）。"""
    from llmsim.model.layers import MixtureOfExpertsLayer
    moe = MixtureOfExpertsLayer("moe", ["x", "routing"], ["y"], num_experts=8,
                                num_experts_per_tok=2, intermediate=64, hidden_size=32,
                                weight=WeightSpec("seed", [1], dtype="bf16"), fused=True,
                                parallel=ParallelConfig(tp_size=4, ep_size=4))
    ops = moe.op_specs()
    kernels = [o.kernel for o in ops]
    dsp, cmb = kernels[3], kernels[-2]
    assert dsp == "dispatch" and cmb == "combine"      # moe_reduce 仍收尾
    dsp, cmb = ops[3], ops[-2]
    assert dsp.inputs == ["x_expand", "moe_moe_topk_ids"]
    assert dsp.outputs == ["x_dispatched"]
    assert cmb.inputs == ["moe_moe_down_output", "moe_moe_topk_ids"]
    assert cmb.outputs == ["moe_combined"]
    # gateup 消费 dispatch 后的激活
    assert ops[4].inputs[0] == "x_dispatched"


def test_moe_no_dispatch_combine_when_ep1():
    """ep_size=1 无专家并行：不插 dispatch/combine。"""
    from llmsim.model.layers import MixtureOfExpertsLayer
    moe = MixtureOfExpertsLayer("moe", ["x", "routing"], ["y"], num_experts=8,
                                num_experts_per_tok=2, intermediate=64, hidden_size=32,
                                weight=WeightSpec("seed", [1], dtype="bf16"), fused=True)
    kernels = [o.kernel for o in moe.op_specs()]
    assert "dispatch" not in kernels and "combine" not in kernels


def test_moe_weight_shard_axis_experts():
    from llmsim.model.layers import MixtureOfExpertsLayer
    moe = MixtureOfExpertsLayer("moe", ["x", "routing"], ["y"], num_experts=8,
                                num_experts_per_tok=2, intermediate=64, hidden_size=32,
                                weight=WeightSpec("seed", [1], dtype="bf16"), fused=True)
    w13, w2 = moe.weight[0], moe.weight[1]
    assert w13.shard_axis == 0 and w2.shard_axis == 0     # 专家维切分


# ---------------------------------------------------------------------------
# PP 阶段边界 send/receive
# ---------------------------------------------------------------------------
def test_pp_stages_insert_send_receive():
    g = build_graph(_dense_meta(), tp_size=1)
    # profile 构建时无 pp（默认 1）——pp 需经 FrameworkConfig；tp=1 无通信算子
    assert _comm_ops(g) == []


def test_pp_send_receive_inserted_with_framework_pp():
    from llmsim.model.models.base import create_archprofile_obj
    meta = ModelMeta(architecture="LlamaForCausalLM", model_type="llama",
                     num_hidden_layers=4, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=8, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)
    fw = FrameworkConfig(pp_size=2)
    meta.model_profile_cls = get_profile({"model_type": "llama"})
    prof = create_archprofile_obj(meta, fw, expand=False)
    g = prof.graph
    comm = _comm_ops(g)
    kernels = [o.kernel for o in comm]
    assert kernels.count("send") == 1 and kernels.count("receive") == 1
    # send 在 stage0 末层之后、receive 在 stage1 首层之前
    names = [o.name for o in g.operators]
    send_i = next(i for i, o in enumerate(g.operators) if o.kernel == "send")
    recv_i = next(i for i, o in enumerate(g.operators) if o.kernel == "receive")
    assert send_i < recv_i


# ---------------------------------------------------------------------------
# 图级：infershape 干净 + FLOPs 不受通信算子影响
# ---------------------------------------------------------------------------
def test_graph_infershape_clean_with_comm_ops():
    g = build_graph(_dense_meta(), tp_size=2)
    comm = _comm_ops(g)
    assert comm, "dense 图应含 allreduce（o_proj/down 行并行）"
    from llmsim.model.execution import infer_shapes
    from llmsim.model.statistics import compute_flops_graph
    issues = infer_shapes(g, batch=2, seq=16)
    assert [i for i in issues if i.level == "error"] == []
    fl = compute_flops_graph(g, tokens=16)
    assert fl > 0


def test_v3_graph_comm_ops():
    V3 = {
        "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
        "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 8,
        "num_key_value_heads": 8, "vocab_size": 1000, "intermediate_size": 256,
        "moe_intermediate_size": 64, "n_routed_experts": 8, "num_experts_per_tok": 2,
        "first_k_dense_replace": 1, "kv_lora_rank": 8, "q_lora_rank": 16,
        "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8,
    }
    m = extract_model_meta(V3)
    # dispatch/combine 仅 ep_size>1 插入（EP 须覆盖整个并行世界）
    cls = get_profile({"model_type": m.model_type, "architectures": [m.architecture]})
    prof = cls(m, FrameworkConfig(tp_size=2, ep_size=2), expand=False)
    kernels = {o.kernel for o in _comm_ops(prof.graph)}
    assert {"allreduce", "dispatch", "combine"} <= kernels


def test_shared_dispatch_packs_pairs_once_and_combine_restores_local_shape():
    from llmsim.model.operators import create_operator
    dispatch = create_operator('send', 'dispatch', attrs={'world_size': 8, 'pool_batch': 128})
    ids = [32, 1, 8]
    packed = dispatch.infer_shapes([[*ids, 7168], ids])
    assert packed == [[128, 7168]]  # 128 个全池 token × 8 专家 ÷ 8 卡
    assert dispatch.attrs['effective_pairs'] == 128
    gemm = create_operator('gate', 'group_matmul', attrs={'effective_pairs': 128})
    inputs = [packed[0], [32, 7168, 4096], ids]
    assert gemm.infer_shapes(inputs) == [[128, 4096]]
    assert gemm.infer_flops(inputs) == 7_516_192_768
    combine = create_operator('recv', 'combine', attrs={'world_size': 8})
    assert combine.infer_shapes([packed[0], ids]) == [[32, 1, 8, 7168]]
