# tests/test_deepseek_layers.py
import pytest

from helpers import build_graph, make_profile, spec_stats
from llmsim.config import FrameworkConfig
from llmsim.model.execution import infer_shapes
from llmsim.model.models import get_profile
from llmsim.model.metadata import extract_model_meta
from llmsim.model.structure.registry import _layer_registry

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
V4 = {
    "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
    "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
    "num_experts_per_tok": 6, "num_nextn_predict_layers": 1,
    "q_lora_rank": 1536, "index_topk": 512, "index_n_heads": 64,
    "index_head_dim": 128, "o_groups": 16, "o_lora_rank": 1024,
    "hc_mult": 4, "hc_sinkhorn_iters": 20, "sliding_window": 128,
    "compress_rates": {"compressed_sparse_attention": 4,
                       "heavily_compressed_attention": 128},
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
    "expert_dtype": "fp4",
}


def test_builders_registered():
    for t in ("mla_moe", "mla_dense", "v4_moe"):
        assert _layer_registry.builder(t) is not None


def test_v3_folded_spec_structure():
    g = build_graph(extract_model_meta(V3), tp_size=2)
    dls = g.spec.decode_layers
    assert [(d.layer_type, d.num_layers) for d in dls] == \
        [("mla_dense", 3), ("mla_moe", 58), ("mtp", 1)]
    types = {o.op_type for o in g.operators}
    assert {"mla_q_a", "mla_q_b", "mla_kv_a", "attn_mla",
            "moe_router", "moe_gateup", "moe_down", "bmm"}.issubset(types)
    assert "qkv_proj" not in types and "mla_kv_b" not in types
    issues = infer_shapes(g, batch=2, seq=16)
    assert [i for i in issues if i.level == "error"] == []


def test_v3_expanded_counts_layers():
    g = build_graph(extract_model_meta(V3), tp_size=1, expand=True)
    assert sum(1 for o in g.operators if o.op_type == "mla_q_a") == 61


def test_v3_weight_components_match_old_formula():
    ws = spec_stats(extract_model_meta(V3))
    by = {c.name: c for c in ws.components}
    assert {"embed", "mla", "dense_ffn", "routed_experts", "router", "mtp",
            "lm_head"} <= set(by)
    m = extract_model_meta(V3)
    h, ql, kl, qn, qr, vd = (m.hidden_size, m.q_lora_rank, m.kv_lora_rank,
                             m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim)
    nh = m.num_attention_heads
    mla_each = (h * ql + ql * nh * (qn + qr) + h * (kl + qr) + kl * nh * (qn + vd)
                + h * nh * vd + 2 * h + ql + kl)
    assert by["mla"].params == mla_each * 61
    assert by["dense_ffn"].params == 3 * h * m.intermediate_size * 3
    per_expert = 3 * h * m.moe_intermediate_size
    sparse = 58
    assert by["routed_experts"].params == (m.n_routed_experts + 1) * per_expert * sparse
    assert by["routed_experts"].active_params == \
        (m.num_experts_per_tok + 1) * per_expert * sparse
    assert by["router"].params == h * m.n_routed_experts * sparse
    assert by["mtp"].params == (mla_each + (m.n_routed_experts + 1) * per_expert
                                + h * m.n_routed_experts + h * 2 * h + 2 * h) * 1


def test_v3_official_totals():
    ws = spec_stats(extract_model_meta(V3))
    assert ws.total_params == pytest.approx(682.6e9, rel=0.001)
    assert ws.main_params == pytest.approx(671.0e9, rel=0.001)
    assert ws.active_excl_embed == pytest.approx(36.6e9, rel=0.01)
    assert ws.active_incl_embed == pytest.approx(37.6e9, rel=0.01)


def test_v32_indexer_component():
    ws = spec_stats(extract_model_meta(V32))
    by = {c.name: c for c in ws.components}
    idx = by["indexer"]
    m = extract_model_meta(V32)
    each = (m.q_lora_rank * m.index_n_heads * m.index_head_dim
            + (m.index_n_heads + m.index_head_dim) * m.hidden_size)
    assert idx.params == each * 61
    assert idx.params > 0


def test_v4_router_component_present():
    """V4 路由改为 LinearLayer（h·E）；tid2eid 查找表为 buffer 不计入。"""
    ws = spec_stats(extract_model_meta(V4))
    router = next(c for c in ws.components if c.name == "router")
    assert router.params > 0
    assert "tid2eid" not in {c.name for c in ws.components}


def test_mla_absorb_kv_path():
    """MLA 吸收态结构：kv_b 上投影被 absorb_k/absorb_v bmm 取代（参数逐项
    对齐旧 5 矩阵公式：nh*kl*qn + nh*vd*kl ≡ kl*nh*(qn+vd)）。"""
    m = extract_model_meta(V3)
    g = build_graph(m, tp_size=2)
    # fp8 下 absorb 层为 [quant, quant_matmul] 对；折叠 = mla_dense + mla_moe
    # 两个 spec 各含 absorb_k/absorb_v（同名折叠）→ 4 个 quant_matmul
    absorbs = [o for o in g.operators if o.op_type == "bmm" and o.kernel == "quant_matmul"]
    # 折叠两 spec（dense=_l0 / moe=_l1）各含 absorb_k/absorb_v → 4 个 quant_matmul
    assert {o.name for o in absorbs} == \
        {"absorb_k_l0_quant_matmul", "absorb_v_l0_quant_matmul",
         "absorb_k_l1_quant_matmul", "absorb_v_l1_quant_matmul"}
    assert len(absorbs) == 4
    issues = infer_shapes(g, batch=2, seq=16)
    assert [i for i in issues if i.level == "error"] == []


@pytest.mark.parametrize('framework,tp,pcp,dcp,heads,rows,decode_heads', [
    ('sglang', 4, 2, 1, 64, 9, 64),
    ('sglang', 4, 4, 1, 128, 5, 128),
    ('vllm', 1, 4, 1, 128, 6, 128),
    ('vllm', 4, 2, 8, 32, 10, 128),
    ('vllm', 8, 1, 4, 16, 17, 64),
])
def test_cp_mla_projection_storage_and_execution(framework, tp, pcp, dcp, heads, rows, decode_heads):
    fw = FrameworkConfig(framework=framework, tp_size=tp, pcp_size=pcp, dcp_size=dcp)
    g = get_profile(V32)(extract_model_meta(V32), fw).graph
    for prefill, length, q, local_heads in [(True, 17, rows, heads), (False, 1, 1, decode_heads)]:
        view = g.for_phase(prefill=prefill)
        assert not infer_shapes(view, batch=2, seq=length)
        assert view.tensor('x_pos').shape == [2, q]
        assert view.tensor('x_pre_l0').shape == [2, q, 7168]
        assert view.tensor('w_q_a_l0').shape == [1536, 7168]
        assert view.tensor('w_kv_a_l0').shape == [576, 7168]
        assert view.tensor('w_q_b_l0').shape == [heads * 192, 1536]
        assert view.tensor('w_q_b_l0_scale').shape == [heads * 192 // 128, 12]
        assert view.tensor('w_qn_absorbk_l0').shape == [heads, 512, 128]
        assert view.tensor('w_qn_absorbv_l0').shape == [heads, 128, 512]
        assert view.tensor('w_o_l0').shape == [7168, heads * 128]
        assert view.tensor('ctx_3d_l0').shape == [2, q, heads * 128]
        assert view.tensor('attn_out_l0').shape == [2, q, 7168]
        assert view.tensor('w_gateup_l0').shape == [36864 // tp, 7168]
        assert view.tensor('x_post_l0').shape[1] == (length if framework == 'sglang' else q)
        attn = next(o for o in view.operators if o.kernel == 'attention')
        assert attn.attrs['projection_num_heads'] == heads
        assert view.tensor(attn.inputs[0]).shape == [2, q, local_heads * 576]
        assert view.tensor(attn.inputs[1]).shape == [2, length, 576]
        reduces = [op.attrs['world_size'] for op in view.operators
                   if op.kernel == 'allreduce' and op.outputs == ['attn_out_l0']]
        assert reduces == ([128 // heads] if heads < 128 else [])


@pytest.mark.parametrize('batch,seq,dp', [(1, 1, 1), (3, 1, 4), (2, 17, 1), (1, 64, 4)])
def test_ep_preserves_token_layout_and_counts_only_routed_pairs(batch, seq, dp):
    fw = FrameworkConfig(tp_size=8, ep_size=8, dp_size=dp)
    g = get_profile(V3)(extract_model_meta(V3), fw).graph.for_phase(prefill=seq > 1)
    assert not infer_shapes(g, batch=batch, seq=seq)
    ops = {op.op_type: op for op in g.operators}
    assert g.tensor(ops['combine'].outputs[0]).shape == [batch, seq, 9, 7168]
    # 路由 8 + 共享 1；同一副本内摊给 8 个 EP rank，不能因其他 DP 副本增加。
    pairs = batch * seq * 9 / 8
    for kind, width in [('moe_gateup', 4096), ('moe_down', 2048)]:
        op = ops[kind]
        shapes = [g.tensor(i).shape for i in op.inputs]
        assert op.infer_flops(shapes) == pytest.approx(2 * pairs * 7168 * width)


def test_cp_v4_grouped_output_and_ep_padding():
    fw = FrameworkConfig(framework='sglang', tp_size=4, pcp_size=2, ep_size=4)
    g = get_profile(V4)(extract_model_meta(V4), fw).graph
    assert not infer_shapes(g, batch=2, seq=17)
    assert g.tensor('grouped_o_a_sliding_attention.weight').shape == [8, 1024, 4096]
    assert g.tensor('o_proj_sliding_attention.weight').shape == [7168, 8192]
    assert not any(op.op_type == 'ffn_input_layout' for op in g.operators)
    dispatch = next(op for op in g.operators if op.kernel == 'dispatch')
    combine = next(op for op in g.operators if op.kernel == 'combine')
    assert g.tensor(dispatch.outputs[0]).shape == [63, 7168]  # 2 × 9 × 7 / (EP/PCP)
    assert g.tensor(combine.outputs[0]).shape[:2] == [2, 9]
    serial = spec_stats(extract_model_meta(V4))
    assert g.spec.weight_stats.total_params == serial.total_params
    assert g.spec.weight_stats.active_excl_embed == serial.active_excl_embed
    gate = next(op for op in g.operators if op.op_type == 'moe_gateup')
    # PCP 已将查询切到 9 行，此时 EP 内还有 4/2 个副本，不能再除以 4。
    shapes = [g.tensor(i).shape for i in gate.inputs]
    assert gate.infer_flops(shapes) == pytest.approx(2 * (2 * 9 * 7 / 2) * 7168 * 6144)
    router = next(op for op in g.operators if op.op_type == 'hash_moe_router')
    assert g.tensor(router.inputs[1]).shape == [2, 9]
    with pytest.raises(ValueError, match='Attention TP'):
        g.for_phase(prefill=False, parallel=FrameworkConfig(tp_size=4).parallel)


@pytest.mark.parametrize('expand', [False, True])
def test_shared_ep_reinference_and_phase_isolation(expand):
    cfg = dict(V3, num_hidden_layers=2, first_k_dense_replace=0, num_nextn_predict_layers=0)
    fw = FrameworkConfig(tp_size=2, dp_size=4, ep_size=8)
    g = get_profile(cfg)(extract_model_meta(cfg), fw, expand).graph
    assert not infer_shapes(g, batch=2, seq=4)
    dec = g.for_phase(prefill=False)
    for total in (5, 8, 6):
        assert not infer_shapes(dec, batch=2, seq=1, pool_batch=total)
        for op in dec.operators:
            if op.op_type not in ('moe_gateup', 'moe_down'):
                continue
            assert not {'dp_size', 'ep_size', 'token_replicas'} & op.attrs.keys()
            assert op.attrs['effective_pairs'] == total * 9 / 8
            assert dec.tensor(op.inputs[0]).shape[0] == (total * 9 + 7) // 8
    assert next(op for op in g.operators if op.kernel == 'dispatch').attrs['effective_pairs'] == 36
    with pytest.raises(ValueError, match='pool_batch'):
        infer_shapes(dec, batch=2, seq=1, pool_batch=9)


def test_shared_ep_prefill_uses_local_pcp_rows_once():
    fw = FrameworkConfig(framework='sglang', tp_size=4, pcp_size=2, dp_size=2, ep_size=8)
    g = get_profile(V3)(extract_model_meta(V3), fw).graph
    assert not infer_shapes(g, batch=2, seq=16, pool_batch=3)
    dispatch = next(op for op in g.operators if op.kernel == 'dispatch')
    assert dispatch.attrs['effective_pairs'] == 3 * 16 * 9 / 8
    combine = next(op for op in g.operators if op.kernel == 'combine')
    assert g.tensor(combine.outputs[0]).shape == [2, 8, 9, 7168]
