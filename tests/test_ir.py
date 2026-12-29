from llmsim.model.structure import Graph, TensorSpec
from llmsim.model.operators import OperatorSpec, create_operator
from llmsim.model.structure import ModelSpec
from llmsim.model.layers import VocabEmbeddingLayer, WeightSpec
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
    ms = ModelSpec(id="t", architecture="T")
    ms.add_embed(VocabEmbeddingLayer("embed", ["input_ids"], ["emb"],
                                     weight=WeightSpec("w_emb", [100, 128])))
    g = Graph(meta=make_meta(), spec=ms)
    assert g.tensors is g.spec.tensors
    assert g.operators == g.spec.operators
    assert g.operators[0].op_type == "embedding"
    assert g.operators[0].layer == "embed"
    assert g.operators[0].op_type == "embedding"

def test_operator_spec_rename():
    # graph.Operator 是以 ops_dtype 分类的 ABC（Task 2/3）的旧别名，已删除；
    # 具体实例经 create_operator 工厂创建，attrs["op_type"] 保留细粒度布局。
    op = create_operator("x", "attention", ["q"], ["c"], attrs={"op_type": "attn"})
    assert op.name == "x_attention" and op.op_type == "attn"
    assert isinstance(op, OperatorSpec)
    op2 = create_operator("y", "activation", ["a"], ["b"],
                          attrs={"op_type": "linear"})
    assert isinstance(op2, OperatorSpec)
