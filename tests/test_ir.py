from llmsim.graph.ir import TensorSpec, Operator, Graph
from llmsim.model.metadata import ModelMeta

def make_meta():
    return ModelMeta(architecture="LlamaForCausalLM", model_type="llama",
                     num_hidden_layers=2, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=8, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)

def test_tensor_spec():
    t = TensorSpec(name="x", dtype="bf16", shape=[1, 4, 128])
    assert t.numel == 512
    assert t.elem_bytes == 2
    assert abs(t.size_kb - 1.0) < 1e-9

def test_tensor_symbolic_numel_none():
    t = TensorSpec(name="x", shape=[])
    assert t.numel is None and t.size_kb is None

def test_graph_ops():
    g = Graph(meta=make_meta(), tp_size=1, expanded=False, num_layers=2)
    g.add_tensor(TensorSpec("emb", shape=[1, 4, 128]))
    op = Operator("embed", "embedding", ["input_ids"], ["emb"], layer="embed")
    g.add_operator(op)
    assert g.tensor("emb").consumers == ["embed"]
    assert g.topo_operators()[0].op_type == "embedding"
