from helpers import build_graph
from llmsim.model.statistics import compute_flops_graph, memory_traffic_graph
from llmsim.model.execution import infer_shapes, run_validation
from llmsim.model.metadata import ModelMeta, extract_model_meta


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
    assert g.tensor("ctx").shape == [2, 64, 8 * 16]
    # lm_head 前的 index_array 做 last-token gather：logits/probs 仅采样位置
    assert g.tensor("y_n_index_array").shape == [2, 1, 128]
    assert g.tensor("logits").shape == [2, 1, 1000]
    assert g.tensor("probs").shape == [2, 1, 1000]


def test_dense_fused_attention_shapes():
    g = build_graph(meta(), tp_size=1)
    issues = infer_shapes(g, batch=2, seq=64)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensors["ctx"].shape == [2, 64, 8 * 16]        # n_heads_pc * head_dim
    assert g.tensors["gateup_out"].shape == [2, 64, 1024]   # 2*intermediate
    assert g.tensors["act"].shape == [2, 64, 512]           # intermediate (half)


def test_dense_tp2_split():
    g = build_graph(meta(), tp_size=2)
    infer_shapes(g, batch=1, seq=4)
    # tp=2 时张量 shape 为每卡口径（全宽 = shape * tp）；数据重聚由
    # *_allreduce 通信算子承托（attrs 记录 world_size）
    assert g.tensor("qkv").shape == [1, 4, (8 + 2 * 4) * 16 // 2]
    assert g.tensor("ctx").shape == [1, 4, 8 * 16 // 2]
    qkv = next(o for o in g.operators if o.op_type == "qkv_proj")
    # qkv_proj attrs 记录全量头数（每卡切分体现在张量 shape 上）
    assert qkv.attrs["num_attention_heads"] == 8
    assert qkv.attrs["num_key_value_heads"] == 4
    attn = next(o for o in g.operators if o.op_type == "attn")
    # attention attrs 为每卡口径
    assert attn.attrs["num_heads"] == 4            # 8 // tp
    assert attn.attrs["num_kv_heads"] == 2         # 4 // tp
    ar = next(o for o in g.operators if o.op_type == "allreduce" and "o_proj" in o.name)
    assert ar.attrs["world_size"] == 2


def test_prefill_decode_graph_views_do_not_resplit_weights():
    from llmsim.config import FrameworkConfig
    from llmsim.graph.dump import graph_to_dict
    from llmsim.model.statistics import graph_flops_by_kind
    from llmsim.model.models.generic import GenericProfile
    from llmsim.model.statistics import ModelWork
    from llmsim.model.statistics import operator_stats

    m = meta()
    m.num_key_value_heads = 1
    for expand in (False, True):
        g = GenericProfile(m, FrameworkConfig(tp_size=4, dcp_size=4), expand).graph
        assert not infer_shapes(g, batch=1, seq=17)
        original = graph_to_dict(g)
        dec = g.for_phase(prefill=False)
        assert not infer_shapes(dec, batch=1, seq=1)
        assert graph_to_dict(dec)['phase'] == 'decode'
        for graph, heads, length in [(g, 2, 17), (dec, 8, 1)]:
            attn = next(op for op in graph.operators if op.kernel == 'attention')
            proj = next(op for op in graph.operators if op.op_type == 'o_proj')
            assert attn.attrs['num_heads'] == heads
            assert attn.attrs['prefill_num_heads'] == 2
            assert attn.attrs['decode_num_heads'] == 8
            assert attn.attrs['num_kv_heads'] == 1
            assert graph.tensor(attn.inputs[0]).shape == [1, length, heads * 16]
            assert graph.tensor(attn.outputs[0]).shape == [1, length, heads * 16]
            assert graph.tensor(proj.inputs[0]).shape == [1, length, 2 * 16]
        assert graph_flops_by_kind(g, tokens=17)['attention'] == 4 * 17 * 17 * 2 * 16
        expected = 4 * 33 * 8 * 16  # ceil(129 / 4) 个本地 KV；Decode 不得再次乘扩头系数
        for graph in (g, dec):
            assert graph_flops_by_kind(graph, kv_len=129)['attention'] == expected
        assert not infer_shapes(dec, batch=1, seq=1, kv_len=129)
        assert ModelWork.aggregate(operator_stats(dec)).attention_flops == expected
        assert memory_traffic_graph(g, kv_len=129) > memory_traffic_graph(g, kv_len=1)
        restored = dec.for_phase(prefill=True)
        assert not infer_shapes(restored, batch=1, seq=17)
        assert graph_to_dict(restored) == graph_to_dict(g) == original


def test_sglang_attention_tp_and_odd_prefill_restore():
    from llmsim.config import FrameworkConfig
    from llmsim.model.statistics import graph_flops_by_kind
    from llmsim.model.models.generic import GenericProfile

    fw = FrameworkConfig(framework='sglang', tp_size=4, pcp_size=2)
    g = GenericProfile(meta(), fw).graph
    assert not infer_shapes(g, batch=2, seq=17)
    attn = next(op for op in g.operators if op.kernel == 'attention')
    assert attn.attrs['num_heads'] == 4 and attn.attrs['num_kv_heads'] == 2
    assert g.tensor(attn.inputs[0]).shape == [2, 9, 4 * 16]
    assert g.tensor(attn.inputs[1]).shape == [2, 17, 2 * 16]
    assert g.tensor(attn.outputs[0]).shape == [2, 9, 4 * 16]
    assert attn.attrs['projection_num_heads'] == 4
    assert g.tensor('qkv').shape == [2, 9, (4 + 2 * 2) * 16]
    assert g.tensor('layer0_qkv.weight').shape == [128, 128]
    assert g.tensor('ctx').shape == [2, 9, 4 * 16]
    assert g.tensor('layer0_o.weight').shape == [128, 64]
    assert g.tensor('attn_out').shape == [2, 9, 128]
    assert g.tensor('x_post').shape == [2, 17, 128]
    assert g.tensor('y_mlp').shape == [2, 9, 128]
    assert g.tensor('y_n_full').shape == [2, 17, 128]
    assert not any(o.op_type == 'attention_input_layout' for o in g.operators)
    assert graph_flops_by_kind(g, tokens=17)['attention'] == 4 * 2 * 9 * 17 * 4 * 16


def test_validation_catches_bad_input():
    g = build_graph(meta(), tp_size=1)
    infer_shapes(g)
    g.tensor("qkv").shape = [1, 4, 3]
    issues = run_validation(g)
    assert len([i for i in issues if i.level == "error"]) >= 1


def test_registry_keyed_by_ops_dtype():
    from llmsim.model.operators.base_operator import _op_registry
    assert {"matmul", "bmm", "attention", "moe", "norm", "activation",
            "io", "rope"} <= set(_op_registry.all())


def test_infershape_structure_via_op_classes():
    g = build_graph(meta(), tp_size=1)
    issues = infer_shapes(g, batch=2, seq=64)
    assert not [i for i in issues if i.level == "error"]
    assert g.tensors["qkv"].shape == [2, 64, (8 + 2 * 4) * 16]
    assert g.tensors["ctx"].shape == [2, 64, 8 * 16]


def test_compute_flops_and_memory_traffic_run():
    g = build_graph(meta(), tp_size=1)
    infer_shapes(g, batch=2, seq=64)
    assert compute_flops_graph(g, tokens=64) > 0
    assert memory_traffic_graph(g) > 0
    assert memory_traffic_graph(g, batch=2, seq=64, kv_len=128) > 0


DEEPSEEK_V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128,
    "num_key_value_heads": 128, "vocab_size": 129280, "intermediate_size": 18432,
    "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "num_experts_per_tok": 8, "first_k_dense_replace": 3,
    "num_nextn_predict_layers": 1, "kv_lora_rank": 512, "q_lora_rank": 1536,
    "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                            "scale_fmt": "ue8m0"},
}


def test_deepseek_infershape_no_errors():
    m = extract_model_meta(DEEPSEEK_V3)
    g = build_graph(m, tp_size=2)
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    # 折叠 spec 以 expand=True 构建（_l{li} 后缀）+ num_layers 计数：
    # dense 前缀 = _l0，稀疏 moe 组 = _l1
    assert g.tensors["q_latent_l0"].shape == [2, 64, 1536]
    assert g.tensors["q_latent_l1"].shape == [2, 64, 1536]
    assert g.tensors["ctx_l1"].shape[0:2] == [2, 64]


def test_deepseek_v4_infershape_no_errors():
    v4 = {
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "num_hidden_layers": 4, "hidden_size": 7168, "num_attention_heads": 128,
        "num_key_value_heads": 1, "vocab_size": 129280, "head_dim": 512,
        "moe_intermediate_size": 3072, "n_routed_experts": 384, "n_shared_experts": 1,
        "num_experts_per_tok": 6, "q_lora_rank": 1536, "index_topk": 512,
        "index_n_heads": 64, "index_head_dim": 128, "o_groups": 16,
        "o_lora_rank": 1024, "hc_mult": 4, "compress_rates": {
            "compressed_sparse_attention": 4, "heavily_compressed_attention": 128},
    }
    m = extract_model_meta(v4)
    g = build_graph(m, tp_size=2)
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []
    assert g.tensors["csum_compressed_sparse_attention"].shape[0:2] == [2, 16]
