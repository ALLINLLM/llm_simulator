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


def test_active_params_topk_share_and_shared_full():
    lay = layer(shared_experts=1)
    w13, w2, s13, s2 = lay.weight
    assert w13.active_params == 2 * 32 * 128 and w2.active_params == 2 * 64 * 32
    assert s13.active_params == s13.flat_params   # shared 恒激活
    assert all(x.kind == "routed_experts" for x in lay.weight)


def test_shared_experts_dims_not_double_counted():
    lay = layer(shared_experts=2)
    shared = lay.weight[2:]
    assert [s.name for s in shared] == [
        "moe.shared0.w13.weight", "moe.shared0.w2.weight",
        "moe.shared1.w13.weight", "moe.shared1.w2.weight",
    ]
    assert all(s.dims[0] == 1 for s in shared)
    assert sum(s.flat_params for s in shared) == 2 * (32 * 128 + 64 * 32)


def test_op_specs_uses_per_weight_dtype_and_out_dims():
    ops = layer().op_specs()
    assert [o.op_type for o in ops] == ["moe_gateup", "silu_mul", "moe_down"]
    g, _act, d = ops
    assert g.attrs["weight_dtype"] == "fp8" and d.attrs["weight_dtype"] == "fp8"
    assert g.attrs["topk"] == 2 and d.attrs["topk"] == 2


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
