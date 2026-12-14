"""需求 22：deepseek v3.2 折叠图 dot 连线去重。

折叠 = mla_dense + mla_moe 两个 spec（同名算子、不同 num_layers attrs，
FLOPs 依赖两份实例展开计数），dot 渲染不得因此画出重复连线。
"""
from pathlib import Path

from helpers import build_graph
from llmsim.graph.dump import dump_dot
from llmsim.model.metadata import extract_model_meta

V32 = {
    "architectures": ["DeepseekV32ForCausalLM"], "model_type": "deepseek_v32",
    "num_hidden_layers": 4, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3, "num_nextn_predict_layers": 1,
    "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64, "v_head_dim": 128,
    "index_topk": 2048, "index_n_heads": 64, "index_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}


def _dot_lines(cfg, expand):
    import tempfile
    g = build_graph(extract_model_meta(cfg), tp_size=2, expand=expand)
    with tempfile.TemporaryDirectory() as td:
        path = dump_dot(g, Path(td))
        return path.read_text().splitlines()


def _duplicate_edge_lines(lines):
    edges = [ln.strip() for ln in lines if "->" in ln and ln.strip().endswith(";")]
    seen, dups = set(), []
    for e in edges:
        if e in seen:
            dups.append(e)
        seen.add(e)
    return dups


def test_v32_folded_dot_has_no_duplicate_edges():
    dups = _duplicate_edge_lines(_dot_lines(V32, expand=False))
    assert dups == [], f"v3.2 折叠图存在重复连线: {dups[:5]}"


def test_v32_expanded_dot_has_no_duplicate_edges():
    dups = _duplicate_edge_lines(_dot_lines(V32, expand=True))
    assert dups == []


def test_v3_v4_folded_dot_has_no_duplicate_edges():
    v3 = dict(V32, model_type="deepseek_v3")
    v3.pop("index_topk"), v3.pop("index_n_heads"), v3.pop("index_head_dim")
    assert _duplicate_edge_lines(_dot_lines(v3, expand=False)) == []
    v4 = dict(V32, model_type="deepseek_v4", num_key_value_heads=1, head_dim=512,
              moe_intermediate_size=3072, n_routed_experts=384, num_experts_per_tok=6,
              q_lora_rank=1536, index_topk=512, o_groups=16, o_lora_rank=1024,
              hc_mult=4, sliding_window=128,
              compress_rates={"compressed_sparse_attention": 4,
                              "heavily_compressed_attention": 128},
              architectures=["DeepseekV4ForCausalLM"],
              quantization_config={"quant_method": "fp8",
                                   "weight_block_size": [128, 128],
                                   "scale_fmt": "ue8m0", "expert_dtype": "fp4"})
    assert _duplicate_edge_lines(_dot_lines(v4, expand=False)) == []


def test_folded_dot_keeps_both_fold_groups_attrs():
    """去重只作用于连线/节点渲染；算子实例（含各折叠组 num_layers）保留。"""
    g = build_graph(extract_model_meta(V32), tp_size=2, expand=False)
    mla = [o for o in g.operators
          if o.name.startswith("mla_q_a") and o.kernel == "quant_matmul"]
    assert sorted(o.attrs.get("num_layers") for o in mla) == [3, 58] or \
        sorted(o.attrs.get("num_layers") for o in mla) == [1, 3]
