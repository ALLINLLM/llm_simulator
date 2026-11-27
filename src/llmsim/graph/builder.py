from __future__ import annotations

from .ir import Graph, Operator, TensorSpec
from ..model.metadata import ModelMeta


def _base_ops(meta: ModelMeta, tp_size: int) -> list[Operator]:
    h = meta.hidden_size
    n_out = meta.num_attention_heads + 2 * meta.num_key_value_heads
    qkv_dim = n_out * meta.head_dim
    return [
        Operator("embed", "embedding", ["input_ids"], ["x_embed"],
                 attrs={"vocab": meta.vocab_size, "hidden": h}, layer="embed"),
        Operator("norm_pre", "rmsnorm", ["x_embed"], ["x_pre"],
                 attrs={"hidden": h, "tp": None}, layer="embed"),
        Operator("layer0_qkv", "qkv_proj", ["x_pre"], ["qkv"],
                 attrs={"tp": "column", "dim": qkv_dim,
                        "out_dim_per_card": qkv_dim // tp_size,
                        "num_heads_per_card": meta.num_attention_heads // tp_size,
                        "num_kv_heads_per_card": meta.num_key_value_heads // tp_size,
                        "head_dim": meta.head_dim},
                 layer="layer0"),
        Operator("layer0_rotary", "rotary", ["qkv"], ["qkv_rot"],
                 attrs={"head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_attn_reshape", "attn_reshape", ["qkv_rot"], ["q", "k", "v"],
                 attrs={"head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_attn_score", "attn_score", ["q", "k"], ["score"],
                 attrs={"tp": "kv_heads", "head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_attn_softmax", "attn_softmax", ["score"], ["score_sm"],
                 attrs={}, layer="layer0"),
        Operator("layer0_attn_v", "attn_v", ["score_sm", "v"], ["ctx"],
                 attrs={"tp": "kv_heads", "head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_attn_concat", "attn_concat", ["ctx"], ["ctx_full"],
                 attrs={"head_dim": meta.head_dim}, layer="layer0"),
        Operator("layer0_o_proj", "o_proj", ["ctx_full"], ["attn_out"],
                 attrs={"tp": "row", "dim": h}, layer="layer0"),
        Operator("layer0_resid_attn", "residual_add", ["x_pre", "attn_out"], ["y_attn"],
                 attrs={"mode": "attn"}, layer="layer0"),
        Operator("layer0_norm_post", "rmsnorm", ["y_attn"], ["x_post"],
                 attrs={"hidden": h, "tp": None}, layer="layer0"),
        Operator("layer0_up", "up_proj", ["x_post"], ["up"],
                 attrs={"tp": "column", "dim": meta.intermediate_size,
                        "out_dim_per_card": meta.intermediate_size // tp_size},
                 layer="layer0"),
        Operator("layer0_gate", "gate_proj", ["x_post"], ["gate"],
                 attrs={"tp": "column", "dim": meta.intermediate_size,
                        "out_dim_per_card": meta.intermediate_size // tp_size},
                 layer="layer0"),
        Operator("layer0_silu_mul", "silu_mul", ["up", "gate"], ["act"],
                 attrs={}, layer="layer0"),
        Operator("layer0_down", "down_proj", ["act"], ["mlp_out"],
                 attrs={"tp": "row", "dim": meta.intermediate_size}, layer="layer0"),
        Operator("layer0_resid_mlp", "residual_add", ["y_attn", "mlp_out"], ["y_mlp"],
                 attrs={"mode": "mlp"}, layer="layer0"),
    ]


def _moe_block_ops(meta: ModelMeta, tp_size: int) -> list[Operator]:
    h = meta.hidden_size
    mi = meta.moe_intermediate_size or meta.intermediate_size
    return [
        Operator("layer0_moe_router", "moe_router", ["x_post"], ["routing"],
                 attrs={"tp": "experts", "num_experts": meta.num_experts or 0,
                        "num_experts_per_card": (meta.num_experts or 0) // tp_size,
                        "num_experts_per_tok": meta.num_experts_per_tok or 1},
                 layer="layer0"),
        Operator("layer0_moe_experts", "moe_experts", ["x_post", "routing"], ["expert_out"],
                 attrs={"tp": "experts", "intermediate": mi,
                        "num_experts_per_card": (meta.num_experts or 0) // tp_size},
                 layer="layer0"),
        Operator("layer0_moe_down", "down_proj", ["expert_out"], ["mlp_out"],
                 attrs={"tp": "row", "dim": mi}, layer="layer0"),
        Operator("layer0_resid_mlp", "residual_add", ["y_attn", "mlp_out"], ["y_mlp"],
                 attrs={"mode": "mlp"}, layer="layer0"),
    ]


def build_graph(meta: ModelMeta, *, tp_size: int = 1, expand: bool = False) -> Graph:
    g = Graph(meta=meta, tp_size=tp_size, expanded=expand,
              num_layers=meta.num_hidden_layers)
    g.add_tensor(TensorSpec("input_ids", dtype="int64"))
    for op in _base_ops(meta, tp_size):
        g.add_operator(op)

    if meta.is_moe:
        keep = [o for o in g.operators
                if o.op_type not in ("up_proj", "gate_proj", "silu_mul", "down_proj")
                and not (o.op_type == "residual_add" and o.attrs.get("mode") == "mlp")]
        g.operators = keep
        for op in _moe_block_ops(meta, tp_size):
            if op.name not in {o.name for o in g.operators}:
                g.operators.append(op)

    tail_stream = "y_mlp"
    if expand:
        n_layers = meta.num_hidden_layers
        layer_tpl = [o for o in g.operators if o.layer == "layer0"]
        index = next(i for i, o in enumerate(g.operators) if o.layer == "layer0")
        g.operators = [o for o in g.operators
                       if o.layer != "layer0" and not (o.layer == "embed" and o.name == "norm_pre")]
        new_ops = []
        stream = "x_embed"
        for li in range(n_layers):
            npre = Operator(name=f"norm_pre{li}", op_type="rmsnorm",
                            inputs=[stream], outputs=[f"x_pre_l{li}"],
                            attrs={"hidden": meta.hidden_size, "tp": None},
                            layer=f"layer{li}", certainty="template")
            npre.attrs["num_layers"] = n_layers
            new_ops.append(npre)
            for op in layer_tpl:
                in_t = [("x_pre_l{}".format(li) if t == "x_pre" else f"{t}_l{li}")
                        for t in op.inputs]
                out_t = [f"{t}_l{li}" for t in op.outputs]
                nop = Operator(name=op.name.replace("layer0", f"layer{li}"),
                               op_type=op.op_type, inputs=in_t, outputs=out_t,
                               attrs=dict(op.attrs), layer=f"layer{li}",
                               certainty=op.certainty)
                nop.attrs["num_layers"] = n_layers
                new_ops.append(nop)
            stream = f"y_mlp_l{li}"
        tail_stream = stream
        g.operators[index:index] = new_ops

    g.add_operator(Operator("norm_final", "rmsnorm", [tail_stream], ["y_n"],
                            attrs={"hidden": meta.hidden_size, "tp": None},
                            layer="lm_head"))
    g.add_operator(Operator("lm_head", "lm_head", ["y_n"], ["logits"],
                            attrs={"vocab": meta.vocab_size, "hidden": meta.hidden_size,
                                   "tp": "column",
                                   "out_dim_per_card": meta.vocab_size // tp_size},
                            layer="lm_head"))
    g.add_operator(Operator("softmax", "softmax", ["logits"], ["probs"], layer="lm_head"))

    for op in g.operators:
        if op.layer == "layer0" and not expand:
            op.attrs["num_layers"] = meta.num_hidden_layers
    return g
