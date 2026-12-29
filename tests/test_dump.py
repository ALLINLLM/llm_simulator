import json
from helpers import build_graph
from llmsim.model.execution import infer_shapes
from llmsim.graph.dump import graph_to_dict, dump_json, dump_dot
from llmsim.model.structure import Graph
from llmsim.model.layers import LayerSpec
from llmsim.model.structure import ModelSpec
from llmsim.model.operators import create_operator as create_operator_
from llmsim.model.metadata import ModelMeta

def meta():
    return ModelMeta(architecture="YForCausalLM", model_type="y",
                     num_hidden_layers=1, hidden_size=64, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, intermediate_size=256,
                     vocab_size=500, max_position_embeddings=512)

def test_graph_dict_structure(tmp_path):
    g = build_graph(meta(), tp_size=1)
    infer_shapes(g, batch=1, seq=8)
    d = graph_to_dict(g)
    assert "operators" in d and "tensors" in d and "model" in d
    assert d["tp_size"] == 1

def test_export_uses_model_step_counts_without_profile():
    from llmsim.model.execution import execution_graph
    from llmsim.model.statistics import compute_flops_graph
    from llmsim.model.execution import ExecutionContext

    g = build_graph(meta(), tp_size=2)
    assert all('work' not in op for op in graph_to_dict(g)['operators'])
    step = ExecutionContext.create(g.spec.parallel, prefill=True, batch=2, width=8, kv=16, repeats=3)
    view = execution_graph(g, step)
    exported = graph_to_dict(view)
    assert exported['execution']['repeats'] == 3
    assert exported['execution']['global_kv'] == 16
    assert sum(op['work']['flops'] for op in exported['operators']) == compute_flops_graph(view)
    edge = next(op for op in exported['operators'] if op['op_type'] == 'allreduce')
    assert edge['work']['calls'] == 3
    assert edge['work']['wire'] == 3 * 2 * 8 * 64 * 2


def test_graph_tensors_producer_consumers_connected():
    g = build_graph(meta(), tp_size=1)
    infer_shapes(g, batch=1, seq=8)
    d = graph_to_dict(g)
    tq = d["tensors"]["qkv"]
    assert tq["producer"]
    assert tq["consumers"]
    assert d["tensors"]["x_embed"]["consumers"]

def test_dump_json_dot(tmp_path):
    g = build_graph(meta(), tp_size=2)
    infer_shapes(g, batch=2, seq=16)
    j = dump_json(g, tmp_path)
    assert j.exists() and json.loads(j.read_text())["tp_size"] == 2
    dot = dump_dot(g, tmp_path)
    assert dot.exists()
    text = dot.read_text()
    assert text.startswith("digraph")
    assert "qkv_proj" in text and ("->" in text)

class _EdgeProducer(LayerSpec):
    def op_specs(self):
        return [create_operator_("producer", "matmul", outputs=["t_data"])]

class _EdgeConsumer(LayerSpec):
    def op_specs(self):
        return [create_operator_("consumer", "activation", inputs=["t_data"], outputs=["out"])]

def test_dot_edge_direction(tmp_path):
    ms = ModelSpec(id="e", architecture="E")
    ms.add_embed(_EdgeProducer("producer"))
    ms.add_lm_head(_EdgeConsumer("consumer"))
    g = Graph(meta=meta(), spec=ms)
    text = dump_dot(g, tmp_path).read_text()
    assert '"producer_matmul" -> "t_data"' in text
    assert '"t_data" -> "consumer_activation"' in text
    assert '"t_data" -> "producer_matmul"' not in text
    assert '"consumer" -> "t_data"' not in text


def _layer_meta(n_layers):
    return ModelMeta(architecture="ZForCausalLM", model_type="z",
                     num_hidden_layers=n_layers, hidden_size=64, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, intermediate_size=256,
                     vocab_size=500, max_position_embeddings=512)


def test_dot_collapsed_other_layers(tmp_path):
    g = build_graph(_layer_meta(3), tp_size=1, expand=False)
    infer_shapes(g, batch=1, seq=8)
    text = dump_dot(g, tmp_path).read_text()
    assert all(ord(c) < 128 for c in text)
    assert "of 3" in text and "layer 1..2" in text
    assert '"layer0_down_matmul" -> "y_mlp"' in text
    assert '"y_mlp" -> "layer_more_3"' in text
    assert '"layer_more_3" -> "y_mlp_final"' in text
    assert '"y_mlp_final" -> "norm_final_norm"' in text
    assert '"y_mlp" -> "norm_final_norm"' not in text
    assert '"y_mlp_final" [shape=box' in text


def test_dot_no_collapse_for_single_layer(tmp_path):
    g = build_graph(_layer_meta(1), tp_size=1, expand=False)
    infer_shapes(g, batch=1, seq=8)
    text = dump_dot(g, tmp_path).read_text()
    assert "layer_more" not in text


def test_dot_expanded_serial_layers(tmp_path):
    g = build_graph(_layer_meta(2), tp_size=1, expand=True)
    infer_shapes(g, batch=1, seq=8)
    text = dump_dot(g, tmp_path).read_text()
    assert '"layer0_down_matmul" -> "y_mlp_l0"' in text
    assert '"y_mlp_l0" -> "norm_pre1_norm"' in text
    assert '"norm_pre1_norm" -> "x_pre_l1"' in text
    assert '"layer1_down_matmul" -> "y_mlp_l1"' in text
    assert '"y_mlp_l1" -> "norm_final_norm"' in text
    assert "layer_more" not in text
