# tests/test_moe_layer.py
import pytest

from llmsim.model.layers.base_layer import MixtureOfExpertsLayer, WeightSpec
from llmsim.model.metadata import extract_model_meta


def layer(**over):
    kw = dict(name="moe", inputs=["x", "routing"], outputs=["y"], num_experts=8,
              num_experts_per_tok=2, intermediate=64, hidden_size=32,
              weight=WeightSpec("seed", [1], dtype="fp8"),
              parallel=None, fused=True)
    kw.update(over)
    return MixtureOfExpertsLayer(**kw)


def test_weights_are_w13_w2_with_seed_dtype():
    w = layer().weight
    names = [x.name for x in w]
    assert names == ["moe.w13.weight", "moe.w2.weight"]
    assert [x.dtype for x in w] == ["fp8", "fp8"]
    assert w[0].dims == [8, 32, 128] and w[1].dims == [8, 64, 32]


def test_active_params_topk_share_fused():
    """R26：shared 与 routed 融合——w13/w2 dims[0]=E+S，active=(topk+shared) 份额。"""
    lay = layer(shared_experts=1)
    w13, w2 = lay.weight
    assert w13.dims == [9, 32, 128] and w2.dims == [9, 64, 32]
    assert w13.active_params == (2 + 1) * 32 * 128
    assert w2.active_params == (2 + 1) * 64 * 32
    assert all(x.kind == "routed_experts" for x in lay.weight)


def test_shared_experts_fused_not_double_counted():
    lay = layer(shared_experts=2)
    w13, w2 = lay.weight
    assert w13.dims[0] == 10 and w2.dims[0] == 10
    assert w13.active_params == (2 + 2) * 32 * 128
    assert w13.flat_params == 10 * 32 * 128


def test_op_specs_selects_experts_first():
    """R27：先对专家选择（topk），再走分组专家计算；fp8 权重自动插 quant 对。"""
    ops = layer().op_specs()
    assert [o.op_type for o in ops] == ["dispatch", "topk", "act_quant",
                                        "moe_gateup", "silu_mul", "act_quant",
                                        "moe_down", "moe_reduce", "combine"]
    dsp, tk, gq_x, gq, _act, dq_x, down, _red, cmb = ops
    assert dsp.inputs == ["x"] and dsp.outputs == ["x_dispatched"]
    assert cmb.inputs == ["y"] and cmb.outputs == ["y"]
    assert tk.inputs == ["routing"]
    assert tk.outputs == ["moe_moe_topk_weights", "moe_moe_topk_ids"]
    assert gq.kernel == "quant_group_matmul"
    assert gq.inputs == ["moe_gateup_x_quant", "moe_gateup_x_scale",
                         "moe.w13.weight", "moe.w13.weight_scale",
                         "moe_moe_topk_ids"]
    assert down.inputs == ["moe_down_x_quant", "moe_down_x_scale",
                         "moe.w2.weight", "moe.w2.weight_scale",
                         "moe_moe_topk_ids"]
    assert down.outputs == ["moe_moe_down_output"]
    assert gq.attrs["weight_dtype"] == "fp8" and down.attrs["weight_dtype"] == "fp8"
    assert gq.attrs["topk"] == 2 and down.attrs["topk"] == 2


def test_scale_bound_on_weights_with_quant():
    """R25：scale 随 weight 管理（WeightSpec.scale_dims），由层绑定。"""
    from llmsim.comm.quant import QuantSpec
    lay = layer(quant=QuantSpec(method="fp8", block=(128, 128), scale_bytes=1.0))
    w13, w2 = lay.weight
    assert w13.scale_dims == [8, 1, 1] and w13.scale_dtype == "fp8"
    assert w2.scale_dims == [8, 1, 1]


def test_matmul_topk_flops():
    from llmsim.model.operators import create_operator
    o = create_operator("m", "matmul", ["x", "w"], ["y"],
                        attrs={"topk": 4, "op_type": "moe_gateup"})
    assert o.infer_flops([[2, 8, 32], [32, 16]]) == 2 * 2 * 8 * 32 * 16 * 4


def test_generic_moe_builder_graph_infers_clean():
    from helpers import build_graph
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 8, "intermediate_size": 128,
        "vocab_size": 100, "max_position_embeddings": 64,
        "num_local_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
    })
    g = build_graph(meta, tp_size=2)
    from llmsim.graph.infershape import infer_shapes
    issues = infer_shapes(g, batch=2, seq=16)
    assert [i for i in issues if i.level == "error"] == []
    types = [o.op_type for o in g.operators]
    assert types.count("qkv_proj") == 1           # 重复 qkv 已删
    assert "moe_gateup" in types and "moe_down" in types
    assert g.spec.weight_stats.total_params > 0
