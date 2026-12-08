# tests/test_registry.py
from llmsim.model.registry import (
    LayerRegistry, LayerEntry, ModelRegistry, register_layer, register_model,
    _layer_registry, _model_registry,
)
from llmsim.model.operators.base_operator import OpRegistry, _op_registry
from helpers import build_graph
from llmsim.model.metadata import ModelMeta, extract_model_meta


def _meta():
    return ModelMeta(architecture="XForCausalLM", model_type="x",
                     num_hidden_layers=1, hidden_size=128, num_attention_heads=8,
                     num_key_value_heads=4, head_dim=16, intermediate_size=512,
                     vocab_size=1000, max_position_embeddings=512)


def _mt_config(model_type: str) -> dict:
    base = {
        "num_hidden_layers": 2, "hidden_size": 256, "num_attention_heads": 8,
        "num_key_value_heads": 8, "vocab_size": 4096, "intermediate_size": 512,
        "moe_intermediate_size": 64, "n_routed_experts": 8, "num_experts_per_tok": 2,
        "q_lora_rank": 32, "kv_lora_rank": 16, "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4, "v_head_dim": 8,
    }
    return dict(base, model_type=model_type)


def test_op_registry_keyed_by_ops_dtype():
    assert {"matmul", "bmm", "attention", "moe", "norm", "activation", "io",
            "rope"} <= set(_op_registry.all())


def test_op_registry_round_trip():
    r = OpRegistry()
    r.register(_op_registry.get("matmul"))          # 类对象注册
    assert r.get("matmul") is _op_registry.get("matmul")
    r.deregister("matmul")
    assert r.get("matmul") is None


def test_layer_register_and_builder():
    assert _layer_registry.builder("dense") is not None
    assert _layer_registry.builder("moe") is not None

    def fake_builder(a, b):
        return a + b

    register_layer("my_layer", fake_builder)
    assert _layer_registry.builder("my_layer")(1, 2) == 3
    assert _layer_registry.builder("no_such_layer") is None
    assert "my_layer" in _layer_registry.all()


def test_model_registry_dispatch():
    class FakeProfile:
        family = "fake"

    r = ModelRegistry()
    r.register(r"fakemodel.*", FakeProfile)
    assert r.profile_for("fakemodel_1") is FakeProfile
    assert r.profile_for("other") is None
    r.deregister_all()
    assert r.profile_for("fakemodel_1") is None


def test_default_model_registry_has_entries():
    assert len(_model_registry._models) >= 1
    assert _model_registry.profile_for("llama") is not None


def test_unknown_op_type_falls_back_to_io_graceful():
    from llmsim.model.layers.base_layer import _KernelLayer
    from llmsim.graph.infershape import infer_shapes
    g = build_graph(_meta())
    g.spec.lm_head.append(_KernelLayer("mystery", "no_such_op", ["x_embed"], ["zzz"]))
    issues = infer_shapes(g)
    # 未知 op_type 经 _ops_dtype_for 回落到 "io"，不再走 no-registry 错误路径
    errors = [i for i in issues if i.level == "error"]
    assert not any("no registry entry" in i.message for i in errors)
    assert len(g.tensors["zzz"].shape) == 3


def test_arity_mismatch_is_error():
    from llmsim.model.layers.base_layer import _KernelLayer
    from llmsim.graph.infershape import infer_shapes
    g = build_graph(_meta())
    g.spec.lm_head.append(_KernelLayer("bad_resid", "residual_add", ["x_embed"], ["zzz"]))
    issues = infer_shapes(g)
    # 元数不符（residual_add 单输入）在 infer 阶段硬失败并产出 error issue
    errors = [i for i in issues if i.level == "error"]
    assert any("infer_shapes failed" in i.message for i in errors)
    assert not g.tensors["zzz"].shape


def test_model_type_only_routing_no_architectures():
    from llmsim.model.models import get_profile
    cases = {"deepseek_v3": "deepseek_v3", "deepseek_r1_flash": "deepseek_v3",
             "deepseek_v32": "deepseek_v32", "deepseek_v4": "deepseek_v4",
             "llama": "generic"}
    for model_type, family in cases.items():
        assert get_profile(_mt_config(model_type)).family == family


def test_model_type_only_deepseek_v3_builds_mla_ops():
    m = extract_model_meta(_mt_config("deepseek_v3"))
    types = {o.op_type for o in build_graph(m).operators}
    assert "mla_q_a" in types and "qkv_proj" not in types
