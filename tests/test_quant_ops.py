"""FP8 在线量化算子建模：BaseLinearLayer / MixtureOfExpertsLayer 的 quantop 前插。

fp8（或 int8 族）权重层：BaseLinearLayer.op_specs 输出
[QuantOp(x → x_quant, x_scale), QuantMatmulOp(x_quant, x_scale, weight_quant,
weight_scale)]；MoE 层 gateup/down 前各插一个 QuantOp，matmul 变
quant_group_matmul。bf16 权重层保持单 matmul 不变。
"""
import pytest

from helpers import build_graph, spec_stats
from llmsim.model.execution import infer_shapes
from llmsim.model.layers import (
    ReplicateLinearLayer, ColumnParallelLinearLayer, MixtureOfExpertsLayer, WeightSpec,
)
from llmsim.model.metadata import extract_model_meta


def lin(**over):
    kw = dict(name="l0_qkv", inputs=["x"], outputs=["y"], op_type="qkv_proj",
              weight=WeightSpec("w", [8, 4], dtype="fp8"), parallel=None)
    kw.update(over)
    return ReplicateLinearLayer(**kw)


def moe(**over):
    kw = dict(name="moe", inputs=["x", "routing"], outputs=["y"], num_experts=8,
              num_experts_per_tok=2, intermediate=64, hidden_size=32,
              weight=WeightSpec("seed", [1], dtype="fp8"), parallel=None, fused=True)
    kw.update(over)
    return MixtureOfExpertsLayer(**kw)


# ---------------------------------------------------------------------------
# ReplicateLinearLayer
# ---------------------------------------------------------------------------
def test_fp8_linear_emits_quant_then_quant_matmul():
    ops = lin().op_specs()
    assert [o.kernel for o in ops] == ["quant", "quant_matmul"]
    q, mm = ops
    assert q.inputs == ["x"] and q.outputs == ["l0_qkv_x_quant", "l0_qkv_x_scale"]
    assert mm.inputs == ["l0_qkv_x_quant", "l0_qkv_x_scale", "w", "w_scale"]
    assert mm.outputs == ["y"]
    assert mm.attrs["weight_dims"] == [8, 4] and mm.attrs["weight_dtype"] == "fp8"


def test_bf16_linear_keeps_single_matmul():
    ops = lin(weight=WeightSpec("w", [8, 4], dtype="bf16")).op_specs()
    assert [o.kernel for o in ops] == ["matmul"]
    assert ops[0].inputs == ["x", "w"] and ops[0].outputs == ["y"]


def test_fp8_linear_shapes_flops():
    q, mm = lin().op_specs()
    ins = [[2, 16, 4], [2, 16, 1], [8, 4], [1, 1]]
    assert q.infer_shapes([[2, 16, 4]]) == [[2, 16, 4], [2, 16, 1]]
    assert q.infer_flops([[2, 16, 4]]) == 3 * 2 * 16 * 4
    assert mm.infer_shapes(ins) == [[2, 16, 8]]
    assert mm.infer_flops(ins) == 2 * 2 * 16 * 4 * 8


def test_fp8_linear_memory_reads_quant_bytes():
    q, mm = lin().op_specs()
    ins = [[2, 16, 4], [2, 16, 1], [8, 4], [1, 1]]
    dts = ["fp8", "fp32", "fp8", "fp32"]
    # 权重/激活均按输入张量 dtype 读入，不再叠加 attrs 权重流量
    mem = mm.infer_memory(ins, dts, [[2, 16, 8]], ["bf16"])
    assert mem == 2 * 16 * 4 * 1.0 + 2 * 16 * 1.0 * 4 + 8 * 4 * 1.0 + 1 * 4.0 \
        + 2 * 16 * 8 * 2.0


def test_fp8_column_tp_quant_pair_uses_single_card_dims():
    """列并行 TP>1 时量化对保留：attrs weight_dims 为单卡切分后 dims。"""
    from llmsim.model.structure import ParallelConfig
    l = ColumnParallelLinearLayer("l0_qkv", ["x"], ["y"], op_type="qkv_proj",
                                  weight=WeightSpec("w", [8, 4], dtype="fp8"),
                                  parallel=ParallelConfig(tp_size=2))
    ops = l.op_specs()
    assert [o.kernel for o in ops] == ["quant", "quant_matmul"]
    assert ops[-1].attrs["weight_dims"] == [4, 4]      # 输出维 ÷ tp 后进 attrs
    assert ops[-1].attrs["weight_dtype"] == "fp8"


# ---------------------------------------------------------------------------
# MixtureOfExpertsLayer
# ---------------------------------------------------------------------------
def test_moe_fp8_seed_topk_first_with_fp8_attrs():
    """fp8 seed 自动推导 act_quant（R25 group_wise 量化路径）。

    MoE op 链现为 topk → unsqueeze → expand →（[dispatch]）→ gateup →
    silu_mul → down →（[allreduce]/[combine]）→ moe_reduce，ep_size=1 时
    无 dispatch/combine。"""
    ops = moe().op_specs()
    assert [o.op_type for o in ops] == ["topk", "unsqueeze", "expand", "act_quant",
                                        "moe_gateup", "silu_mul", "act_quant",
                                        "moe_down", "moe_reduce"]
    g, d = ops[4], ops[7]
    assert g.kernel == "quant_group_matmul" and d.kernel == "quant_group_matmul"
    assert g.attrs["weight_dtype"] == "fp8" and d.attrs["weight_dtype"] == "fp8"
    assert g.attrs["weight_dims"] == [8, 32, 128] and d.attrs["weight_dims"] == [8, 64, 32]
    assert g.attrs["hidden_out"] == 128 and d.attrs["hidden_out"] == 32
    assert g.inputs == ["moe_gateup_x_quant", "moe_gateup_x_scale",
                        "moe.w13.weight", "moe.w13.weight_scale",
                        "moe_moe_topk_ids"]
    assert d.inputs[-1] == "moe_moe_topk_ids"


def test_moe_explicit_act_quant_equals_auto():
    """显式 act_quant 与 seed-dtype 自动推导等价。"""
    auto = [o.op_type for o in moe().op_specs()]
    explicit = [o.op_type for o in moe(act_quant="fp8").op_specs()]
    assert auto == explicit == ["topk", "unsqueeze", "expand", "act_quant",
                                "moe_gateup", "silu_mul", "act_quant",
                                "moe_down", "moe_reduce"]


def test_bf16_moe_keeps_group_matmul_kernels():
    ops = moe(weight=WeightSpec("seed", [1], dtype="bf16")).op_specs()
    assert [o.op_type for o in ops] == ["topk", "unsqueeze", "expand",
                                        "moe_gateup", "silu_mul", "moe_down",
                                        "moe_reduce"]
    assert ops[3].kernel == "group_matmul" and ops[5].kernel == "group_matmul"


def test_fp4_moe_also_takes_quant_path():
    """fp4 已纳入量化 dtype 家族（ACTIVATION_QUANT_DTYPES）：同样走 quant 对 + group。"""
    ops = moe(weight=WeightSpec("seed", [1], dtype="fp4")).op_specs()
    assert [o.op_type for o in ops] == ["topk", "unsqueeze", "expand", "act_quant",
                                        "moe_gateup", "silu_mul", "act_quant",
                                        "moe_down", "moe_reduce"]
    assert ops[4].kernel == "quant_group_matmul"


def test_moe_group_shapes_and_flops():
    ops = moe(act_quant="fp8").op_specs()
    gq = ops[4]
    # 非 EP 的 gateup 接收 Expand 已展开的 [b,s,topk,h]，算子不再插入 TopK。
    ins = [[2, 4, 2, 32], [2, 4, 2, 1], [8, 32, 128], [1, 1], [2, 4, 2]]
    assert gq.infer_shapes(ins) == [[2, 4, 2, 128]]
    dq = ops[7]
    # down：[b,s,topk,mi] × w2[E,mi,h] × topk_ids → [b,s,topk,h]
    ins_d = [[2, 4, 2, 64], [2, 4, 2, 1], [8, 64, 32], [1, 1], [2, 4, 2]]
    assert dq.infer_shapes(ins_d) == [[2, 4, 2, 32]]
    # down 的 M 已含 topk 维：flops 不再乘 TOPK/attrs topk（双计修复）
    f_down = dq.infer_flops(ins_d)
    assert f_down == 2 * (2 * 4 * 2) * 64 * 32
    f_gateup = gq.infer_flops(ins)
    assert f_gateup == 2 * (2 * 4) * 32 * 128 * 2


# ---------------------------------------------------------------------------
# builder 级：V3 fp8 全图
# ---------------------------------------------------------------------------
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


def test_v3_fp8_graph_quant_pairs_and_scale_tensors():
    m = extract_model_meta(V3)
    g = build_graph(m, tp_size=2)
    ops = g.operators
    qmms = [o for o in ops if o.kernel == "quant_matmul"]
    assert qmms, "fp8 V3 graph must contain quant_matmul ops"
    names = [o.name for o in ops]
    for o in qmms:
        i = names.index(o.name)
        assert ops[i - 1].kernel == "quant", o.name
    # scale 张量：folded deepseek builder 权重名带 _l{li} 后缀
    assert g.tensors["w_q_a_l0_scale"].shape == [12, 56]
    assert g.tensors["w_q_a_l0_scale"].dtype == "fp32"  # checkpoint UE8M0，运行时 FP32
    assert g.tensors["moe_experts_l1.w13.weight_scale"].dtype == "fp32"
    # w13 [257,7168,4096] block 128 → [257,56,32]，TP 再切输出中间维 axis=2
    # （4096÷2=2048 → 2048/128=16）
    assert g.tensors["moe_experts_l1.w13.weight_scale"].shape == [257, 56, 16]


def test_fp8_scale_precision_without_block_metadata():
    cfg = dict(V3, quantization_config={'quant_method': 'fp8'})
    g = build_graph(extract_model_meta(cfg), tp_size=2)
    for name in ('w_q_a_l0_scale', 'moe_experts_l1.w13.weight_scale'):
        assert g.tensors[name].dtype == 'fp32'
        assert not g.tensors[name].shape  # unknown granularity, not an activation


def test_v3_fp8_graph_infers_clean_and_totals_unchanged():
    m = extract_model_meta(V3)
    g = build_graph(m, tp_size=2)
    issues = infer_shapes(g, batch=2, seq=16)
    assert [i for i in issues if i.level == "error"] == []
    assert spec_stats(m).total_params == pytest.approx(682.6e9, rel=0.001)


def test_mixed_dtype_attention_bf16_no_quant_experts_fp8_quant():
    cfg = dict(V3, num_hidden_layers=2, first_k_dense_replace=1,
               quantization_config={
                   "quant_method": "fp8", "weight_block_size": [128, 128],
                   "layer_dtypes": {"attention": "bf16", "experts": "fp8_e4m3"}})
    m = extract_model_meta(cfg)
    g = build_graph(m, tp_size=1)
    ops = g.operators
    # attention pin bf16 → mla 线性层保持普通 matmul（无 quant 对）
    assert all(o.kernel != "quant_matmul"
               for o in ops if o.name.startswith("mla_"))
    assert g.tensors["w_q_a_l0"].dtype == "bf16"
    # dense 前缀（mlp→fp8）走量化 matmul；MoE 专家（fp8_e4m3）走量化 group
    assert any(o.kernel == "quant_matmul"
               for o in ops if o.name.startswith(("gateup", "down")))
    assert all(o.kernel == "quant_group_matmul"
               for o in ops if o.op_type == "moe_gateup")


def test_v4_fp4_experts_no_quant_group_matmul():
    V4 = dict(V3, model_type="deepseek_v4", num_key_value_heads=1, head_dim=512,
              moe_intermediate_size=3072, n_routed_experts=384,
              num_experts_per_tok=6, q_lora_rank=1536, index_topk=512,
              index_n_heads=64, index_head_dim=128, o_groups=16, o_lora_rank=1024,
              hc_mult=4, sliding_window=128,
              compress_rates={"compressed_sparse_attention": 4,
                              "heavily_compressed_attention": 128},
              architectures=["DeepseekV4ForCausalLM"],
              quantization_config={"quant_method": "fp8",
                                   "weight_block_size": [128, 128],
                                   "scale_fmt": "ue8m0", "expert_dtype": "fp4"})
    m = extract_model_meta(V4)
    g = build_graph(m, tp_size=2)
    issues = infer_shapes(g, batch=2, seq=64)
    assert [i for i in issues if i.level == "error"] == []


# ---------------------------------------------------------------------------
# R25：scale 随 weight 管理（WeightSpec.scale_dims），modelspec 不再单独建函数
# ---------------------------------------------------------------------------
def test_scale_managed_on_weight_spec_not_modelspec():
    from llmsim.model.structure import ModelSpec
    assert not hasattr(ModelSpec, "_add_scale_tensor"), \
        "R25：scale 张量落位并入 _add_weight_tensor，删除独立函数"


def test_builder_weights_carry_scale_dims():
    m = extract_model_meta(V3)
    g = build_graph(m, tp_size=2)
    from llmsim.model.layers import WeightSpec
    fp8_ws = [w for w in g.spec.weight_specs()
              if isinstance(w, WeightSpec) and w.dtype.startswith("fp8")
              and len(w.dims) >= 2]   # 1-D 公式权重（mtp 等）无 scale 形状
    assert fp8_ws, "fp8 模型必须有 fp8 权重"
    for w in fp8_ws:
        assert w.scale_dims and w.scale_dtype, w.name
        assert f"{w.name}_scale" in g.tensors, w.name
    # scale 形状按 block 粒度：w_q_a_l0 [1536,7168] block 128 → [12, 56]
    w_q_a = next(w for w in fp8_ws if w.name == "w_q_a_l0")
    assert w_q_a.scale_dims == [12, 56] and w_q_a.scale_dtype == "fp32"
    # bf16 权重（attention pin）无 scale
    assert all(w.scale_dims is None
               for w in g.spec.weight_specs() if not w.dtype.startswith("fp8"))
