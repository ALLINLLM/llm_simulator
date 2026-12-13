from llmsim.model.layers import (
    DecodeLayerSpec, ModelSpec, WeightSpec, ParallelSpec, LinearLayer, NormLayer,
)
from llmsim.model.layers.base_layer import VocabEmbeddingLayer


def _mini_spec() -> ModelSpec:
    ms = ModelSpec(id="z", architecture="Z")
    ms.add_embed(VocabEmbeddingLayer("embed", ["input_ids"], ["e"],
                                     weight=WeightSpec("w_embed", [100, 8], kind="embed")))
    dl = DecodeLayerSpec(name="layer0", depth=0, layer_type="dense", num_layers=2)
    dl.add(NormLayer("norm_pre", ["e"], ["p"], hidden=8))
    dl.add(LinearLayer("l0_qkv", ["p"], ["q"], op_type="qkv_proj",
                       weight=WeightSpec("w_qkv", [240, 8], kind="layers"),
                       parallel=ParallelSpec(mode="column", out_per_card=240)))
    ms.add_decode_layer(dl)
    ms.add_lm_head(LinearLayer("lm_head", ["y"], ["logits"], op_type="lm_head",
                               weight=WeightSpec("w_lm", [100, 8], kind="lm_head")))
    return ms


def test_weight_specs_lists_unique_weights():
    ws = list(_mini_spec().weight_specs())
    assert sorted(w.name for w in ws) == ["w_embed", "w_lm", "w_qkv"]


def test_ops_carry_weight_dims_and_dtype():
    ln = LinearLayer("l0_qkv", ["p"], ["q"], op_type="qkv_proj",
                     weight=WeightSpec("w_qkv", [240, 8], kind="layers"),
                     parallel=ParallelSpec(mode="column", out_per_card=240))
    (o,) = ln.op_specs()
    assert o.attrs["weight_dims"] == [240, 8] and o.attrs["weight_dtype"] == "bf16"
    assert o.infer_shapes([[2, 64, 8], [240, 8]]) == [[2, 64, 240]]
    assert o.infer_flops([[2, 64, 8], [240, 8]]) == 2 * 2 * 64 * 8 * 240


def test_weight_stats_aggregates_by_kind_and_num_layers():
    from llmsim.model.metadata import extract_model_meta
    ms = _mini_spec()
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 8, "num_attention_heads": 1,
        "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 16,
        "vocab_size": 100, "max_position_embeddings": 64,
    })
    ms.generate_weight_stats(meta)      # 裸 spec 需显式生成（Graph 路径自动调用）
    ws = ms.weight_stats
    by = {c.name: c for c in ws.components}
    assert by["embed"].params == 100 * 8
    assert by["layers"].params == (240 * 8 + 8) * 2      # qkv + norm ×num_layers
    assert by["lm_head"].params == 100 * 8
    assert ms.weight_dtype_map["w_qkv"] == "bf16"


def test_buffer_weights_excluded_from_stats():
    ms = ModelSpec(id="z", architecture="Z")
    ms.add_decode_layer(DecodeLayerSpec(name="layer0", layer_type="dense"))
    rope = __import__("llmsim.model.layers", fromlist=["RopeLayer"]).RopeLayer(
        "rot", ["pos", "q", "k"], ["q_o", "k_o"], head_dim=8, max_position_embeddings=64)
    assert rope.weight.buffer is True
    ms.decode_layers[0].add(rope)
    from llmsim.model.metadata import extract_model_meta
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 1, "hidden_size": 8, "num_attention_heads": 1,
        "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 16,
        "vocab_size": 100, "max_position_embeddings": 64,
    })
    ms.generate_weight_stats(meta)
    assert all(c.name != "rope" for c in ms.weight_stats.components)


def test_active_params_respected():
    w = WeightSpec("w", [8, 4], kind="experts")
    w.active_params = 10
    ms = ModelSpec(id="z", architecture="Z")
    dl = DecodeLayerSpec(name="layer0", layer_type="dense", num_layers=3)
    ms.add_decode_layer(dl)
    # R21：权重必须挂带算子的层 —— 用 LinearLayer 承载（op 消费该权重）
    dl.add(LinearLayer("wonly", ["x"], ["y"], op_type="matmul", weight=w))
    from llmsim.model.metadata import extract_model_meta
    meta = extract_model_meta({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 1, "hidden_size": 8, "num_attention_heads": 1,
        "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 16,
        "vocab_size": 100, "max_position_embeddings": 64,
    })
    ms.generate_weight_stats(meta)
    assert ms.weight_stats.total_params == 32 * 3
    assert ms.weight_stats.active_incl_embed == 10 * 3
