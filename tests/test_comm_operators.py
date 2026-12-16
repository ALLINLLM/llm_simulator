"""R29：并行策略（TP/SP/PP/CP/EP/DP）嵌入 layer 类。

- 权重切分：WeightSpec.shard_axis 由层按 ParallelSpec 标注（column→0，row→1，
  experts→0）；SP==TP 无独立算子、DP 为副本无通信、CP(pcp/dcp) 在
  compute/memory 层建模（_comm_seconds、KV÷cp）。
- 通信算子集中管理于 communication_operator.py：allreduce/allgather/send/
  receive/dispatch/combine/reducescatter；FLOPs=0，形状 passthrough
  （图张量恒全宽，切分经 attrs 表达）。
- 层级插入规则：row 并行 → allreduce；lm_head/embed 的 vocab 维并行 →
  allgather/allreduce；MoE experts → dispatch（进）+ combine（出）；
  PP 阶段边界 → send/receive。
"""
from pathlib import Path

import pytest

from helpers import build_graph
from llmsim.model.layers import LinearLayer, ParallelLmLayer, ParallelSpec, VocabEmbeddingLayer, WeightSpec
from llmsim.model.metadata import extract_model_meta, ModelMeta
from llmsim.model.models import get_profile


def _comm_ops(g):
    from llmsim.model.operators import _ops_dtype_for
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
        from llmsim.model.operators import _ops_dtype_for
        assert _ops_dtype_for(o.ops_dtype) == "communication"
        assert o.infer_shapes([[2, 16, 128]]) == [[2, 16, 128]]
        assert o.infer_flops([[2, 16, 128]]) == 0


# ---------------------------------------------------------------------------
# 权重切分标注（嵌入 layer）
# ---------------------------------------------------------------------------
def _dense_meta():
    return ModelMeta(architecture="LlamaForCausalLM", model_type="llama",
                     num_hidden_layers=1, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=8, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)


def test_weight_shard_axis_marked_by_layer():
    qkv = LinearLayer("l0_qkv", ["x"], ["qkv"], op_type="qkv_proj",
                      weight=WeightSpec("w_qkv", [192, 128]),
                      parallel=ParallelSpec(mode="column", axis=0))
    assert qkv.weight[0].shard_axis == 0
    oproj = LinearLayer("l0_o", ["c"], ["attn_out"], op_type="o_proj",
                        weight=WeightSpec("w_o", [128, 128]),
                        parallel=ParallelSpec(mode="row", axis=1))
    assert oproj.weight[0].shard_axis == 1
    rep = LinearLayer("router", ["x"], ["r"], op_type="matmul",
                      weight=WeightSpec("w_r", [8, 128]),
                      parallel=ParallelSpec())
    assert rep.weight[0].shard_axis is None      # 复制权重无切分


# ---------------------------------------------------------------------------
# 层级通信算子插入
# ---------------------------------------------------------------------------
def test_row_parallel_appends_allreduce():
    oproj = LinearLayer("l0_o", ["c"], ["attn_out"], op_type="o_proj",
                        weight=WeightSpec("w_o", [128, 128]),
                        parallel=ParallelSpec(mode="row", axis=1))
    ops = oproj.op_specs()
    assert ops[0].op_type == "o_proj"
    ar = ops[-1]
    assert ar.kernel == "allreduce"
    from llmsim.model.operators import _ops_dtype_for
    assert _ops_dtype_for(ar.ops_dtype) == "communication"
    assert ar.inputs == ["attn_out"] and ar.outputs == ["attn_out"]   # 原位
    # column 并行（消费方为切分的 attention）不插
    qkv = LinearLayer("l0_qkv", ["x"], ["qkv"], op_type="qkv_proj",
                      weight=WeightSpec("w_qkv", [192, 128]),
                      parallel=ParallelSpec(mode="column", axis=0))
    assert all(o.kernel != "allreduce" for o in qkv.op_specs())


def test_lm_head_column_appends_allgather():
    lm = ParallelLmLayer("lm_head", ["y_n"], ["logits"],
                         weight=WeightSpec("w_lm", [1000, 128]),
                         parallel=ParallelSpec(mode="column", axis=0))
    ops = lm.op_specs()
    assert [o.kernel for o in ops] == ["io", "matmul", "allgather"]
    assert ops[-1].inputs == ["logits"] and ops[-1].outputs == ["logits"]


def test_embedding_row_appends_allreduce():
    emb = VocabEmbeddingLayer("embed", ["input_ids"], ["x_embed"],
                              weight=WeightSpec("w_emb", [1000, 128]),
                              parallel=ParallelSpec(mode="row", axis=0))
    ops = emb.op_specs()
    assert ops[0].op_type == "embedding"
    assert ops[-1].kernel == "allreduce"


def test_moe_experts_dispatch_combine():
    from llmsim.model.layers import MixtureOfExpertsLayer
    moe = MixtureOfExpertsLayer("moe", ["x", "routing"], ["y"], num_experts=8,
                                num_experts_per_tok=2, intermediate=64, hidden_size=32,
                                weight=WeightSpec("seed", [1], dtype="bf16"), fused=True)
    ops = moe.op_specs()
    kernels = [o.kernel for o in ops]
    assert kernels[0] == "dispatch" and kernels[-1] == "combine"
    dsp, cmb = ops[0], ops[-1]
    assert dsp.inputs == ["x"] and dsp.outputs == ["x_dispatched"]
    assert cmb.inputs == ["y"] and cmb.outputs == ["y"]
    # gateup 消费 dispatch 后的激活
    assert ops[2].inputs[0] == "x_dispatched"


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
    # profile 构建时无 pp（默认 1）——pp 需经 FrameworkConfig
    assert not _comm_ops(g) or all(o.kernel in ("allreduce", "allgather")
                                   for o in _comm_ops(g))


def test_pp_send_receive_inserted_with_framework_pp():
    from llmsim.config.config import FrameworkConfig
    from llmsim.model.models.base import create_archprofile_obj
    m = extract_model_meta(_dense_meta().__dict__ | {})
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
    from llmsim.graph.infershape import infer_shapes, compute_flops_graph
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
    g = build_graph(extract_model_meta(V3), tp_size=2)
    kernels = {o.kernel for o in _comm_ops(g)}
    assert {"allreduce", "dispatch", "combine"} <= kernels
