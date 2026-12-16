import pytest

from llmsim.model.layers import (
    WeightSpec, ParallelSpec, LinearLayer, VocabEmbeddingLayer, ParallelLmLayer,
    NormLayer, RopeLayer, AttentionLayer, MixtureOfExpertsLayer,
    DecodeLayerSpec, ModelSpec,
)
from llmsim.model.operators import _ops_dtype_for


@pytest.mark.parametrize("layer,kernels,maps_to,op_types", [
    (VocabEmbeddingLayer("embed", ["in"], ["e"],
                         weight=WeightSpec("w", [100, 8])),
     ["embedding", "allreduce"], ["io", "communication"],
     ["embedding", "allreduce"]),
    (ParallelLmLayer("lm_head", ["y"], ["l"],
                     weight=WeightSpec("w", [100, 8])),
     ["index_array", "lm_head", "allgather"], ["io", "matmul", "communication"],
     ["index_array", "lm_head", "allgather"]),
    (NormLayer("norm", ["x"], ["y"], hidden=8),
     ["rmsnorm"], ["norm"], ["rmsnorm"]),
    (RopeLayer("rotary", ["q"], ["r"], head_dim=8),
     ["rope"], ["rope"], ["rope"]),
    (AttentionLayer("attn", ["qkv"], ["c"], impl="sdpa", num_heads=4,
                    num_kv_heads=2, head_dim=8),
     ["attn"], ["attention"], ["attn"]),
    (MixtureOfExpertsLayer("moe", ["x", "rout"], ["y"], num_experts=8,
                           num_experts_per_tok=2, intermediate=64, hidden_size=8,
                           weight=WeightSpec("w", [64 * 8, 8])),
     ["dispatch", "topk", "group_matmul", "silu_mul", "group_matmul",
      "moe_reduce", "combine"],
     ["communication", "io", "io", "activation", "io", "io", "communication"],
     ["dispatch", "topk", "moe_gateup", "silu_mul", "moe_down",
      "moe_reduce", "combine"]),
])
def test_layer_maps_to_ops_dtype(layer, kernels, maps_to, op_types):
    ops = layer.op_specs()
    # 实例持 raw kernel；registry / 归类键为 ops_dtype 7 类（Task 2/3 契约）
    assert [o.ops_dtype for o in ops] == kernels
    assert [_ops_dtype_for(o.ops_dtype) for o in ops] == maps_to
    assert [o.op_type for o in ops] == op_types

def test_weight_spec_bytes():
    w = WeightSpec(name="qkv", dims=[1536, 128], dtype="fp8")
    assert w.flat_params == 196608
    assert abs(w.bytes() - 196608.0) < 1e-9          # fp8=1B

def test_layer_parallel_defaults():
    p = ParallelSpec()
    assert p.mode == "none" and p.out_per_card is None

def test_linear_layer_op_specs_expand():
    ln = LinearLayer(name="l0_qkv", inputs=["x_pre"], outputs=["qkv"],
                     op_type="qkv_proj",
                     weight=WeightSpec(name="w_qkv", dims=[480, 128]),
                     parallel=ParallelSpec(mode="column", out_per_card=240))
    ops = ln.op_specs()
    assert len(ops) == 1
    o = ops[0]
    assert o.op_type == "qkv_proj" and o.inputs == ["x_pre", "w_qkv"] and o.outputs == ["qkv"]
    assert o.attrs["out_dim_per_card"] == 240 and o.attrs["tp"] == "column"

def test_vocab_embedding_layer():
    v = VocabEmbeddingLayer(name="embed", inputs=["input_ids"], outputs=["x_embed"],
                            weight=WeightSpec(name="w_emb", dims=[32000, 128]))
    o, ar = v.op_specs()
    assert o.op_type == "embedding" and ar.kernel == "allreduce"

def test_lm_head_maps_to_parallel_lm():
    lm = ParallelLmLayer(name="lm_head", inputs=["y_n"], outputs=["logits"],
                         weight=WeightSpec(name="w_lm", dims=[32000, 128]),
                         parallel=ParallelSpec(mode="column", out_per_card=16000))
    idx, o, ag = lm.op_specs()
    assert idx.op_type == "index_array" and idx.inputs == ["y_n"]
    assert ag.kernel == "allgather"
    assert idx.outputs == ["y_n_index_array"]
    assert o.op_type == "lm_head" and o.attrs["out_dim_per_card"] == 16000
    assert o.attrs["tp"] == "column"
    assert o.inputs == ["y_n_index_array", "w_lm"]

def test_norm_and_rope_layers():
    norm = NormLayer(name="norm_pre", inputs=["x"], outputs=["x_pre"], hidden=128)
    (n,) = norm.op_specs()
    assert n.op_type == "rmsnorm" and norm.hidden == 128
    rope = RopeLayer(name="rotary", inputs=["qkv"], outputs=["qkv_rot"], head_dim=16)
    (r,) = rope.op_specs()
    assert r.op_type == "rope" and rope.head_dim == 16

def test_attention_sdpa_fused():
    (a,) = AttentionLayer(name="l0_attn", inputs=["qkv_rot"], outputs=["ctx"],
                          impl="sdpa", num_heads=8, num_kv_heads=4, head_dim=16,
                          parallel=ParallelSpec(mode="kv_heads", num_heads_per_card=8,
                                                num_kv_heads_per_card=4)).op_specs()
    assert a.op_type == "attn" and a.attrs["tp"] == "kv_heads"
    assert a.attrs["num_heads_per_card"] == 8

def test_moe_layer_three_ops():
    ops = MixtureOfExpertsLayer(
        name="l0_moe", inputs=["x_post", "routing"], outputs=["y"],
        num_experts=8, num_experts_per_tok=2, intermediate=256, hidden_size=128,
        weight=WeightSpec(name="w_experts", dims=[256 * 8, 128]),
        parallel=ParallelSpec(mode="experts", out_per_card=8),
        fused=True).op_specs()
    assert [o.op_type for o in ops] == ["dispatch", "topk", "moe_gateup",
                                        "silu_mul", "moe_down", "moe_reduce",
                                        "combine"]
    assert ops[2].attrs["tp"] == "experts"

def test_moe_layer_hidden_out_and_experts_per_card():
    ops = MixtureOfExpertsLayer(
        name="moe", inputs=["x", "routing"], outputs=["y"],
        num_experts=8, num_experts_per_tok=2, intermediate=256, hidden_size=128,
        weight=WeightSpec(name="w", dims=[256 * 8, 128]),
        parallel=ParallelSpec(mode="experts", out_per_card=4),
        fused=True).op_specs()
    _dsp, _tk, gateup, _act, down, _red, _cmb = ops
    assert gateup.attrs["hidden_out"] == 2 * 256       # 2*intermediate（gateup 输出宽）
    assert gateup.attrs["num_experts_per_card"] == 4
    assert down.attrs["num_experts_per_card"] == 4

def test_moe_layer_default_experts_per_card_without_parallel():
    _dsp, _tk, gateup, _act, down, _red, _cmb = MixtureOfExpertsLayer(
        name="moe", inputs=["x", "routing"], outputs=["y"],
        num_experts=256, intermediate=2048, hidden_size=7168,
        weight=WeightSpec(name="w", dims=[2048 * 256, 7168]),
        fused=True).op_specs()
    assert gateup.attrs["num_experts_per_card"] == 256
    assert gateup.attrs["hidden_out"] == 2 * 2048
    assert down.attrs["hidden_out"] == 7168

def test_decode_layer_and_model_assembly():
    dl = DecodeLayerSpec(name="layer0", depth=0, layer_type="dense")
    dl.add(LinearLayer(name="l0_qkv", inputs=["x"], outputs=["q"],
                       op_type="qkv_proj",
                       weight=WeightSpec(name="w", dims=[240, 128]),
                       parallel=ParallelSpec(mode="column", out_per_card=240)))
    dl.add(NormLayer(name="l0_norm", inputs=["y"], outputs=["y2"], hidden=128))
    assert [o.name for o in dl.operators] == ["l0_qkv_matmul", "l0_norm_norm"]

    ms = ModelSpec(id="t", architecture="T")
    ms.add_embed(VocabEmbeddingLayer("embed", ["in"], ["e"],
                                     weight=WeightSpec("w", [100, 8])))
    ms.add_decode_layer(dl)
    ms.add_lm_head(ParallelLmLayer("lm_head", ["y2"], ["logits"],
                                   weight=WeightSpec("w", [100, 8])))
    names = [o.name for o in ms.operators]
    # OperatorSpec.name = name + "_" + kernel（io/matmul/norm 归类后缀）；
    # R29：embed row→allreduce、lm_head column→allgather
    assert names == ["embed_io", "embed_allreduce",
                     "l0_qkv_matmul", "l0_norm_norm",
                     "lm_head_index_array_io", "lm_head_matmul", "lm_head_allgather"]
