from llmsim.graph.builder import build_graph
from llmsim.model.metadata import ModelMeta


def dense_meta():
    return ModelMeta(architecture="LlamaForCausalLM", model_type="llama",
                     num_hidden_layers=2, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=8, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)


def moe_meta():
    m = dense_meta()
    m.num_experts = 8
    m.num_experts_per_tok = 2
    m.moe_intermediate_size = 256
    return m


def test_compact_dense_structure():
    g = build_graph(dense_meta(), tp_size=1, expand=False)
    types = [o.op_type for o in g.operators]
    assert types[0] == "embedding"
    assert types[-1] == "softmax"
    assert [o for o in g.operators if o.layer == "lm_head" and o.op_type == "lm_head"]
    for t in ["qkv_proj", "o_proj", "up_proj", "gate_proj", "down_proj", "residual_add"]:
        assert t in types
    layer0 = [o for o in g.operators if o.layer == "layer0"]
    assert layer0 and layer0[0].attrs.get("num_layers") == 2
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    assert qkv.attrs["tp"] == "column"
    oproj = next(o for o in g.operators if o.op_type == "o_proj")
    assert oproj.attrs["tp"] == "row"


def test_expand_multi_layer():
    g = build_graph(dense_meta(), expand=True)
    layers = {o.layer for o in g.operators}
    assert "layer0" in layers and "layer1" in layers
    assert g.operators[-1].op_type == "softmax"
    assert g.operators[0].op_type == "embedding"


def test_expand_head_after_layers():
    g = build_graph(dense_meta(), expand=True)
    idx_qkv = next(i for i, o in enumerate(g.operators) if o.op_type == "qkv_proj")
    idx_head = next(i for i, o in enumerate(g.operators) if o.op_type == "lm_head")
    idx_soft = next(i for i, o in enumerate(g.operators) if o.op_type == "softmax")
    assert idx_qkv < idx_head < idx_soft


def test_expand_serial_tensors():
    g = build_graph(dense_meta(), tp_size=1, expand=True)
    by_name = {o.name: o for o in g.operators}
    assert by_name["norm_pre0"].outputs == ["x_pre_l0"]
    assert by_name["norm_pre1"].outputs == ["x_pre_l1"]
    assert by_name["norm_pre1"].inputs == ["y_mlp_l0"]
    assert by_name["layer0_qkv"].inputs == ["x_pre_l0"]
    assert by_name["layer1_qkv"].inputs == ["x_pre_l1"]
    assert by_name["layer0_resid_mlp"].outputs == ["y_mlp_l0"]
    assert by_name["layer1_resid_mlp"].outputs == ["y_mlp_l1"]
    norm_final = next(o for o in g.operators
                      if o.op_type == "rmsnorm" and o.layer == "lm_head")
    assert norm_final.inputs == ["y_mlp_l1"]
    names = {t for o in g.operators for t in o.inputs + o.outputs}
    assert "y_mlp_l0" in names and "y_mlp_l1" in names
    assert "y_mlp" not in names


def test_moe_graph():
    g = build_graph(moe_meta())
    types = [o.op_type for o in g.operators]
    assert "moe_router" in types and "moe_experts" in types
    assert "up_proj" not in types
    assert len([o for o in g.operators if o.op_type == "down_proj"]) == 1


def test_moe_order_down_before_resid():
    g = build_graph(moe_meta(), expand=False)
    idx_down = next(i for i, o in enumerate(g.operators) if o.op_type == "down_proj")
    idx_resid_mlp = next(i for i, o in enumerate(g.operators)
                         if o.op_type == "residual_add" and o.attrs.get("mode") == "mlp")
    assert idx_down < idx_resid_mlp
    assert g.operators[-1].op_type == "softmax"


def test_tp_attrs_consistent():
    g = build_graph(dense_meta(), tp_size=2)
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    assert qkv.attrs["out_dim_per_card"] == (8 + 8 * 2) * 16 // 2


def test_residual_stream_tensors_distinct():
    for m in (dense_meta(), moe_meta()):
        g = build_graph(m, tp_size=1, expand=False)
        embed = next(o for o in g.operators if o.op_type == "embedding")
        resid_attn = next(o for o in g.operators
                          if o.op_type == "residual_add" and o.attrs.get("mode") == "attn")
        resid_mlp = next(o for o in g.operators
                         if o.op_type == "residual_add" and o.attrs.get("mode") == "mlp")
        norm_final = next(o for o in g.operators if o.op_type == "rmsnorm" and o.layer == "lm_head")
        assert embed.outputs == ["x_embed"]
        assert resid_attn.outputs == ["y_attn"]
        assert resid_mlp.outputs == ["y_mlp"]
        assert norm_final.inputs == ["y_mlp"]
        assert len({embed.outputs[0], resid_attn.outputs[0], resid_mlp.outputs[0]}) == 3
