from llmsim.graph import Graph, TensorSpec
from helpers import build_graph
from llmsim.model.layers import LinearLayer, NormLayer, VocabEmbeddingLayer, ParallelLmLayer
from llmsim.model.modelspec import ModelSpec
from llmsim.graph.infershape import infer_shapes
from llmsim.model.metadata import extract_model_meta

def meta():
    return extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 16, "intermediate_size": 512,
        "vocab_size": 1000, "max_position_embeddings": 512,
    })

def test_graph_is_assembled_from_spec():
    g = build_graph(meta(), tp_size=1, expand=False)
    assert isinstance(g.spec, ModelSpec)
    assert len(g.spec.decode_layers) == 1                 # 折叠
    assert g.spec.decode_layers[0].layer_type == "dense"
    assert [o.op_type for o in g.spec.operators][0] == "embedding"
    assert [o.op_type for o in g.spec.operators][-1] == "softmax"
    assert g.operators == g.spec.operators

def test_build_graph_expand_per_layer_spec():
    g = build_graph(meta(), expand=True)
    assert len(g.spec.decode_layers) == 2
    assert [d.name for d in g.spec.decode_layers] == ["layer0", "layer1"]

def test_graph_tensors_filled_by_infershape():
    g = build_graph(meta(), tp_size=2)
    issues = infer_shapes(g, batch=2, seq=8)
    assert not [i for i in issues if i.level == "error"]
    # 张量 shape 为全宽（spec 权威）；tp 切分经 attrs out_dim_per_card 表达
    assert g.tensors["qkv"].shape == [2, 8, (8 + 2 * 8) * 16]
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    assert qkv.attrs["out_dim_per_card"] == (8 + 2 * 8) * 16 // 2
    assert qkv.attrs["num_heads_per_card"] == 4
    assert g.spec.tensors is g.tensors

def test_manual_spec_assembly():
    from llmsim.model.layers import DecodeLayerSpec, VocabEmbeddingLayer, WeightSpec
    ms = ModelSpec(id="z", architecture="Z")
    ms.add_embed([VocabEmbeddingLayer("embed", ["input_ids"], ["e"],
                                      weight=WeightSpec("w_emb", [100, 8]))])
    dl = DecodeLayerSpec(name="layer0")
    ms.add_decode_layer(dl)
    g = Graph(meta=meta(), spec=ms)
    assert len(g.operators) == 2   # embedding + allreduce（R29 row 并行）
    assert g.operators[0].op_type == "embedding"

def test_spec_module_removed():
    import importlib, pytest
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("llmsim.graph.spec")
