"""通用层（LayerSpec）单元测试：op_specs 展开 / ParallelSpec 字段 / 线性层
三类并行（column/row/replicate）/ MoE EP+TP 算子链 / 模型装配算子命名。

按当前 src 实现（R29 并行重构后）：
- LinearLayer 拆为 BaseLinearLayer / ReplicateLinearLayer /
  ColumnParallelLinearLayer / RowParallelLinearLayer；层内切分由
  parallel_spec=ParallelSpec(...) 承载（模型级并行仍从 parallel=ParallelConfig
  传入），out_per_card/num_heads_per_card 字段删除。
- 旧 attrs 键 out_dim_per_card/tp/num_experts_per_card 删除，改为
  weight_dims/weight_dtype（dims 已按并行切分）。
- 权重切分维经 WeightSpec.shard_axis 标注（column/experts→0，row→1）。
- row 并行/linear 通信算子输出经 *_communication 中转张量，通信算子名带
  双后缀（如 embed_allreduce_allreduce）；MoE 的 dispatch/combine 仅在
  ep_size>1 时出现，allreduce（TP）仅在 tp_size>1 时出现。
"""
import pytest

from llmsim.model.structure import ModelSpec
from llmsim.model.layers import (
    WeightSpec, ParallelSpec, ReplicateLinearLayer, ColumnParallelLinearLayer,
    RowParallelLinearLayer, VocabEmbeddingLayer, ParallelLmLayer,
    NormLayer, RopeLayer, AttentionLayer, MixtureOfExpertsLayer,
    DecodeLayerSpec,
)
from llmsim.model.operators.base_operator import _ops_dtype_for
from llmsim.model.structure import ParallelConfig


@pytest.mark.parametrize("layer,kernels,maps_to,op_types", [
    # VocabEmbedding 未传并行 → 仅 embedding 查表算子（无 allreduce）
    (VocabEmbeddingLayer("embed", ["in"], ["e"],
                         weight=WeightSpec("w", [100, 8])),
     ["embedding"], ["io"], ["embedding"]),
    # ParallelLmLayer 未传并行 → index_array + lm_head（无 allgather）
    (ParallelLmLayer("lm_head", ["y"], ["l"],
                     weight=WeightSpec("w", [100, 8])),
     ["index_array", "lm_head"], ["io", "matmul"],
     ["index_array", "lm_head"]),
    (NormLayer("norm", ["x"], ["y"], hidden=8),
     ["rmsnorm"], ["norm"], ["rmsnorm"]),
    (RopeLayer("rotary", ["q"], ["r"], head_dim=8),
     ["rope"], ["rope"], ["rope"]),
    (AttentionLayer("attn", ["qkv"], ["c"], impl="sdpa", num_heads=4,
                    num_kv_heads=2, head_dim=8),
     ["attn"], ["attention"], ["attn"]),
    # MoE ep=1：算子链 topk→unsqueeze→expand→gateup→silu_mul→down→moe_reduce
    # （无 dispatch/combine）；group_matmul/moe_reduce 归 io
    (MixtureOfExpertsLayer("moe", ["x", "rout"], ["y"], num_experts=8,
                           num_experts_per_tok=2, intermediate=64, hidden_size=8),
     ["topk", "unsqueeze", "expand", "group_matmul", "silu_mul", "group_matmul",
      "moe_reduce"],
     ["io", "io", "io", "io", "activation", "io", "io"],
     ["topk", "unsqueeze", "expand", "moe_gateup", "silu_mul", "moe_down",
      "moe_reduce"]),
])
def test_layer_maps_to_ops_dtype(layer, kernels, maps_to, op_types):
    ops = layer.op_specs()
    # 实例持 raw kernel；registry / 归类键为 ops_dtype（Task 2/3 契约）
    assert [o.ops_dtype for o in ops] == kernels
    assert [_ops_dtype_for(o.ops_dtype) for o in ops] == maps_to
    assert [o.op_type for o in ops] == op_types

def test_weight_spec_bytes():
    w = WeightSpec(name="qkv", dims=[1536, 128], dtype="fp8")
    assert w.flat_params == 196608
    assert abs(w.bytes() - 196608.0) < 1e-9          # fp8=1B

def test_layer_parallel_defaults():
    p = ParallelSpec()
    assert p.mode is None and p.axis == 0
    assert p.world_size == 1
    assert p.communication_ops_type is None and p.communication_ops_axis == -1

def test_column_parallel_linear_layer_op_specs():
    """列并行层：weight axis=0 ÷tp、shard_axis=0，单 matmul、无通信算子。"""
    ln = ColumnParallelLinearLayer(name="l0_qkv", inputs=["x_pre"], outputs=["qkv"],
                                   op_type="qkv_proj",
                                   weight=WeightSpec(name="w_qkv", dims=[480, 128]),
                                   parallel=ParallelConfig(tp_size=2))
    ops = ln.op_specs()
    assert len(ops) == 1
    o = ops[0]
    assert o.name == "l0_qkv_matmul"
    assert o.op_type == "qkv_proj" and o.ops_dtype == "qkv_proj"
    assert o.inputs == ["x_pre", "w_qkv"] and o.outputs == ["qkv"]
    # 权重 axis=0 切分 + shard 标注；切分后 dims/dtype 写入 attrs
    assert ln.weight[0].dims == [240, 128] and ln.weight[0].shard_axis == 0
    assert o.attrs["weight_dims"] == [240, 128] and o.attrs["weight_dtype"] == "bf16"

def test_row_parallel_linear_layer_op_specs():
    """行并行层：weight axis=1 ÷tp、shard_axis=1；输出经 *_communication
    中转张量进 allreduce（通信算子名带双后缀）。"""
    rw = RowParallelLinearLayer(name="l0_o", inputs=["ctx"], outputs=["attn_out"],
                                op_type="o_proj",
                                weight=WeightSpec(name="w_o", dims=[128, 96]),
                                parallel=ParallelConfig(tp_size=2))
    ops = rw.op_specs()
    assert [o.op_type for o in ops] == ["o_proj", "allreduce"]
    assert rw.weight[0].dims == [128, 48] and rw.weight[0].shard_axis == 1
    mm, ar = ops
    assert mm.inputs == ["ctx", "w_o"]
    assert mm.outputs == ["attn_out_communication"]
    assert mm.attrs["weight_dims"] == [128, 48]
    assert ar.name == "l0_o_allreduce_allreduce"
    assert ar.inputs == ["attn_out_communication"] and ar.outputs == ["attn_out"]

def test_replicate_linear_layer_op_specs():
    """不切分线性层（如 MoE router）：整份权重、无通信算子。"""
    rp = ReplicateLinearLayer("router", ["x"], ["routing"], op_type="matmul",
                              weight=WeightSpec("wr", [8, 128]))
    (o,) = rp.op_specs()
    assert o.name == "router_matmul" and o.op_type == "matmul"
    assert o.inputs == ["x", "wr"] and o.outputs == ["routing"]
    assert rp.weight[0].dims == [8, 128] and rp.weight[0].shard_axis is None

def test_vocab_embedding_layer():
    """词嵌入层：vocab 维（axis=0）÷tp，查表后 allreduce 拼回全词表语义。"""
    v = VocabEmbeddingLayer(name="embed", inputs=["input_ids"], outputs=["x_embed"],
                            weight=WeightSpec(name="w_emb", dims=[32000, 128]),
                            parallel=ParallelConfig(tp_size=2))
    o, ar = v.op_specs()
    assert o.op_type == "embedding" and ar.kernel == "allreduce"
    assert v.weight.dims == [16000, 128] and v.weight.shard_axis == 0

def test_lm_head_maps_to_parallel_lm():
    """lm_head：index_array 取 last token → vocab 维列并行 → allgather 聚合 logits。"""
    lm = ParallelLmLayer(name="lm_head", inputs=["y_n"], outputs=["logits"],
                         weight=WeightSpec(name="w_lm", dims=[32000, 128]),
                         parallel=ParallelConfig(tp_size=2))
    idx, o, ag = lm.op_specs()
    assert idx.op_type == "index_array" and idx.inputs == ["y_n"]
    assert idx.outputs == ["y_n_index_array"]
    assert o.op_type == "lm_head" and o.inputs == ["y_n_index_array", "w_lm"]
    # vocab 维（axis=0）÷tp + shard 标注（ParallelLmLayer 自定义 op_specs，
    # 不写 weight_dims attrs，切分结果看 weight.dims）
    assert lm.weight[0].dims == [16000, 128] and lm.weight[0].shard_axis == 0
    # matmul 输出经 *_communication 中转张量进 allgather
    assert o.outputs == ["logits_communication"]
    assert ag.kernel == "allgather"
    assert ag.inputs == ["logits_communication"] and ag.outputs == ["logits"]

def test_norm_and_rope_layers():
    norm = NormLayer(name="norm_pre", inputs=["x"], outputs=["x_pre"], hidden=128)
    (n,) = norm.op_specs()
    assert n.op_type == "rmsnorm" and norm.hidden == 128
    rope = RopeLayer(name="rotary", inputs=["qkv"], outputs=["qkv_rot"], head_dim=16)
    (r,) = rope.op_specs()
    assert r.op_type == "rope" and rope.head_dim == 16

def test_attention_sdpa_fused():
    """fused 注意力：TP 时按 head 数整分（attrs 内 num_heads/num_kv_heads 各 ÷tp）。"""
    (a,) = AttentionLayer(name="l0_attn", inputs=["qkv_rot"], outputs=["ctx"],
                          impl="sdpa", num_heads=8, num_kv_heads=4, head_dim=16,
                          parallel=ParallelConfig(tp_size=2)).op_specs()
    assert a.op_type == "attn"
    assert a.attrs["num_heads"] == 4 and a.attrs["num_kv_heads"] == 2
    assert a.attrs["head_dim"] == 16 and a.attrs["v_head_dim"] == 16

def test_moe_layer_ep_dispatch_combine_chain():
    """EP>1：dispatch（专家计算前）/combine（moe_reduce 前）进入算子链，
    专家维（axis=0）÷ep 切分进 weight_dims。"""
    moe = MixtureOfExpertsLayer(
        name="l0_moe", inputs=["x_post", "routing"], outputs=["y"],
        num_experts=8, num_experts_per_tok=2, intermediate=256, hidden_size=128,
        parallel=ParallelConfig(tp_size=2, ep_size=2),
        fused=True)
    ops = moe.op_specs()
    assert [o.op_type for o in ops] == ["topk", "unsqueeze", "expand", "dispatch",
                                        "moe_gateup", "silu_mul", "moe_down",
                                        "combine", "moe_reduce"]
    dispatch, gateup, down, combine = ops[3], ops[4], ops[6], ops[7]
    assert dispatch.inputs == ["x_post_expand", "l0_moe_moe_topk_ids"]
    assert dispatch.outputs == ["x_post_dispatched"]
    assert dispatch.attrs["world_size"] == 2 and dispatch.attrs["communication_ops_axis"] == 0
    assert gateup.inputs == ["x_post_dispatched", "l0_moe.w13.weight",
                             "l0_moe_moe_topk_ids"]
    assert combine.inputs == ["l0_moe_moe_down_output", "l0_moe_moe_topk_ids"]
    assert combine.outputs == ["l0_moe_combined"]
    # 专家维 ÷ep；ep 覆盖整个并行世界 → tp 份额 = tp/ep = 1，中间维不再切分
    assert gateup.attrs["weight_dims"] == [4, 128, 512]
    assert down.attrs["weight_dims"] == [4, 256, 128]
    assert [w.dims for w in moe.weight] == [[4, 128, 512], [4, 256, 128]]
    assert [w.shard_axis for w in moe.weight] == [0, 0]

def test_moe_layer_expert_axis_split_attrs():
    """EP 切分口径：hidden_out 仍为全量宽（gateup=2*intermediate、down=hidden_size），
    切分体现在 weight_dims；旧 num_experts_per_card 键已删除。"""
    ops = MixtureOfExpertsLayer(
        name="moe", inputs=["x", "routing"], outputs=["y"],
        num_experts=8, num_experts_per_tok=2, intermediate=256, hidden_size=128,
        parallel=ParallelConfig(tp_size=2, ep_size=2),
        fused=True).op_specs()
    gateup = [o for o in ops if o.op_type == "moe_gateup"][0]
    down = [o for o in ops if o.op_type == "moe_down"][0]
    assert gateup.attrs["hidden_out"] == 2 * 256       # 2*intermediate（gateup 输出宽）
    assert down.attrs["hidden_out"] == 128
    assert "num_experts_per_card" not in gateup.attrs
    assert "num_experts_per_card" not in down.attrs

def test_moe_layer_tp_split_intermediate_axis():
    """TP 切分（ep=1）：w13 切输出中间维 axis=2、w2 切输入中间维 axis=1，
    down 输出经 allreduce 合并。"""
    moe = MixtureOfExpertsLayer(
        name="moe", inputs=["x", "routing"], outputs=["y"],
        num_experts=8, num_experts_per_tok=2, intermediate=64, hidden_size=8,
        parallel=ParallelConfig(tp_size=2),
        fused=True)
    ops = moe.op_specs()
    assert [o.op_type for o in ops] == ["topk", "unsqueeze", "expand", "moe_gateup",
                                        "silu_mul", "moe_down", "allreduce",
                                        "moe_reduce"]
    gateup = [o for o in ops if o.op_type == "moe_gateup"][0]
    down = [o for o in ops if o.op_type == "moe_down"][0]
    ar = [o for o in ops if o.op_type == "allreduce"][0]
    # w13 axis=2（输出中间维）、w2 axis=1（输入中间维）各 ÷tp
    assert gateup.attrs["weight_dims"] == [8, 8, 64]
    assert down.attrs["weight_dims"] == [8, 32, 8]
    assert [w.dims for w in moe.weight] == [[8, 8, 64], [8, 32, 8]]
    assert [w.shard_axis for w in moe.weight] == [0, 0]
    assert ar.inputs == ["moe_moe_down_output"] and ar.outputs == ["moe_allreduce"]

def test_moe_layer_default_full_experts_without_parallel():
    """未传并行：专家维/中间维均不切分，weight_dims 为全量形状。"""
    ops = MixtureOfExpertsLayer(
        name="moe", inputs=["x", "routing"], outputs=["y"],
        num_experts=256, intermediate=2048, hidden_size=7168,
        fused=True).op_specs()
    gateup = [o for o in ops if o.op_type == "moe_gateup"][0]
    down = [o for o in ops if o.op_type == "moe_down"][0]
    assert gateup.attrs["hidden_out"] == 2 * 2048
    assert gateup.attrs["weight_dims"] == [256, 7168, 4096]
    assert down.attrs["hidden_out"] == 7168
    assert down.attrs["weight_dims"] == [256, 2048, 7168]
    assert "dispatch" not in [o.op_type for o in ops]
    assert "combine" not in [o.op_type for o in ops]

def test_decode_layer_and_model_assembly():
    dl = DecodeLayerSpec(name="layer0", depth=0, layer_type="dense")
    dl.add(ColumnParallelLinearLayer(name="l0_qkv", inputs=["x"], outputs=["q"],
                                     op_type="qkv_proj",
                                     weight=WeightSpec(name="w", dims=[480, 128]),
                                     parallel=ParallelConfig(tp_size=2)))
    dl.add(NormLayer(name="l0_norm", inputs=["y"], outputs=["y2"], hidden=128))
    assert [o.name for o in dl.operators] == ["l0_qkv_matmul", "l0_norm_norm"]

    ms = ModelSpec(id="t", architecture="T")
    ms.add_embed(VocabEmbeddingLayer("embed", ["in"], ["e"],
                                     weight=WeightSpec("w", [100, 8]),
                                     parallel=ParallelConfig(tp_size=2)))
    ms.add_decode_layer(dl)
    ms.add_lm_head(ParallelLmLayer("lm_head", ["y2"], ["logits"],
                                   weight=WeightSpec("w", [100, 8]),
                                   parallel=ParallelConfig(tp_size=2)))
    names = [o.name for o in ms.operators]
    # OperatorSpec.name = name + "_" + kernel（io/matmul/norm 归类后缀）；
    # linear/embed/lm 通信算子名带双后缀（R29：embed column→allreduce、
    # lm_head column→allgather，输出经 *_communication 中转张量）
    assert names == ["embed_io", "embed_allreduce_allreduce",
                     "l0_qkv_matmul", "l0_norm_norm",
                     "lm_head_index_array_io", "lm_head_matmul",
                     "lm_head_allgather_allgather"]
