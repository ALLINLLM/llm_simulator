from llmsim.graph.builder import build_graph
from llmsim.graph.infershape import infer_shapes, run_validation
from llmsim.model.metadata import ModelMeta


def meta():
    return ModelMeta(architecture="XForCausalLM", model_type="x",
                     num_hidden_layers=1, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=4, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)


def test_dense_tp1():
    g = build_graph(meta(), tp_size=1)
    issues = infer_shapes(g, batch=2, seq=64)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensor("x_embed").shape == [2, 64, 128]
    assert g.tensor("qkv").shape == [2, 64, (8 + 2 * 4) * 16]
    assert g.tensor("score").shape == [2, 8, 64, 64]
    assert g.tensor("logits").shape == [2, 64, 1000]
    assert g.tensor("probs").shape == [2, 64, 1000]


def test_dense_tp2_split():
    g = build_graph(meta(), tp_size=2)
    infer_shapes(g, batch=1, seq=4)
    assert g.tensor("qkv").shape == [1, 4, (8 + 2 * 4) * 16 // 2]
    assert g.tensor("score").shape == [1, 8 // 2, 4, 4]
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    assert qkv.attrs["num_heads_per_card"] == 4
    assert qkv.attrs["num_kv_heads_per_card"] == 2


def test_validation_catches_bad_input():
    g = build_graph(meta(), tp_size=1)
    infer_shapes(g)
    g.tensor("qkv").shape = [1, 4, 3]
    issues = run_validation(g)
    assert len([i for i in issues if i.level == "error"]) >= 1
