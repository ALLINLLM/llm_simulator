"""需求 21 强约束：weight 必须挂在 LayerSpec 上且被计算算子消费。

- `_WeightsOnlyLayer` 已删除（不允许只承载权重不出算子的层）；
- 全家族折叠/展开图逐层扫描：凡携带 WeightSpec 的 sub_layer，其 op_specs
  产生的算子必须把该权重名作为输入（即权重参与计算）。
"""
import pytest

from helpers import build_graph
from llmsim.model.metadata import extract_model_meta
from llmsim.model.modelspec import ModelSpec

V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3, "num_nextn_predict_layers": 1,
    "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64, "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}
V32 = dict(V3, model_type="deepseek_v32", index_topk=2048, index_n_heads=64,
           index_head_dim=128)
V4 = dict(V3, model_type="deepseek_v4", num_key_value_heads=1, head_dim=512,
          moe_intermediate_size=3072, n_routed_experts=384, num_experts_per_tok=6,
          q_lora_rank=1536, index_topk=512, index_n_heads=64, index_head_dim=128,
          o_groups=16, o_lora_rank=1024, hc_mult=4, sliding_window=128,
          compress_rates={"compressed_sparse_attention": 4,
                          "heavily_compressed_attention": 128},
          architectures=["DeepseekV4ForCausalLM"],
          quantization_config={"quant_method": "fp8",
                               "weight_block_size": [128, 128],
                               "scale_fmt": "ue8m0", "expert_dtype": "fp4"})
GLM5 = {
    "architectures": ["Glm5ForCausalLM"], "model_type": "glm5",
    "num_hidden_layers": 4, "hidden_size": 6144, "num_attention_heads": 48,
    "num_key_value_heads": 8, "vocab_size": 154368, "head_dim": 128,
    "intermediate_size": 10944, "moe_intermediate_size": 2048,
    "n_routed_experts": 160, "n_shared_experts": 1, "num_experts_per_tok": 8,
    "first_k_dense_replace": 1, "num_nextn_predict_layers": 1,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}
LLAMA = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 8,
    "num_key_value_heads": 8, "intermediate_size": 512,
    "vocab_size": 1000, "max_position_embeddings": 512,
}


def test_weights_only_layer_removed():
    import llmsim.model.layers as L
    import llmsim.model.layers.base_layer as bl
    assert not hasattr(L, "_WeightsOnlyLayer")
    assert not hasattr(bl, "_WeightsOnlyLayer")


@pytest.mark.parametrize("cfg", [LLAMA, GLM5, V3, V32, V4],
                         ids=["llama", "glm5", "v3", "v32", "v4"])
@pytest.mark.parametrize("expand", [False, True], ids=["folded", "expanded"])
def test_every_weight_consumed_by_operator(cfg, expand):
    m = extract_model_meta(cfg)
    g = build_graph(m, tp_size=2, expand=expand)
    for dl in g.spec.decode_layers:
        for sl in dl.sub_layers:
            ws = getattr(sl, "weight", None)
            specs = []
            if isinstance(ws, ModelSpec.__mro__[0]):  # pragma: no cover
                pass
            from llmsim.model.layers.base_layer import WeightSpec
            if isinstance(ws, WeightSpec):
                specs = [ws]
            elif isinstance(ws, list):
                specs = [w for w in ws if isinstance(w, WeightSpec)]
            if not specs:
                continue
            ops = sl.op_specs()
            assert ops, f"{dl.name}/{sl.name}: 携带权重但无算子 (R21)"
            consumed = {i for o in ops for i in o.inputs}
            for w in specs:
                assert w.name in consumed, \
                    f"{dl.name}/{sl.name}: 权重 {w.name} 未被任何算子消费 (R21)"


def test_lm_head_and_embed_weights_consumed():
    for cfg in (LLAMA, V3, V4):
        m = extract_model_meta(cfg)
        g = build_graph(m, tp_size=1)
        consumed = {i for o in g.operators for i in o.inputs}
        for section in (g.spec.embed, g.spec.lm_head):
            for sl in section:
                ws = getattr(sl, "weight", None)
                if ws is None:
                    continue
                from llmsim.model.layers.base_layer import WeightSpec
                specs = [ws] if isinstance(ws, WeightSpec) else \
                    [w for w in ws if isinstance(w, WeightSpec)]
                for w in specs:
                    assert w.name in consumed, \
                        f"{w.name} 未被任何算子消费 (R21)"
