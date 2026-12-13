from __future__ import annotations

from ...comm.quant import DTYPE_BYTES
from ..layers import (
    DecodeLayerSpec, LayerSpec, NormLayer, ParallelLmLayer, ParallelSpec,
    VocabEmbeddingLayer, WeightSpec, _KernelLayer, _stream,
)
from ..layers.base_layer import _layer_registry
from ..metadata import ModelMeta
from ..modelspec import ModelSpec
from .base import ArchProfile


class GenericProfile(ArchProfile):
    family = "generic"

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        nkv = meta.num_key_value_heads // tp
        return 2.0 * meta.num_hidden_layers * nkv * meta.head_dim * DTYPE_BYTES[dt] / max(pp, 1)

    def generic_model_spec(self, meta: ModelMeta, tp_size: int, expand: bool) -> ModelSpec:
        ms = ModelSpec(id=self.meta.architecture or "", architecture=meta.architecture or "",
                    config_path=meta.config_path or "")
        ms.add_embed(VocabEmbeddingLayer("embed", ["input_ids"], ["x_embed"],
                                        weight=WeightSpec("embed.weight",
                                                        [meta.vocab_size, meta.hidden_size]),
                                        parallel=ParallelSpec(mode="row",
                                                                out_per_card=meta.vocab_size // tp_size)))
        n = meta.num_hidden_layers if expand else 1
        dense_b = _layer_registry.builder("dense")
        moe_b = _layer_registry.builder("moe")
        if meta.is_moe:
            n_dense = meta.first_k_dense_replace or 0
            if expand:
                for li in range(n):
                    ms.add_decode_layer(
                        (dense_b if li < n_dense else moe_b)(meta, tp_size, li, True))
            elif n_dense:
                dl = dense_b(meta, tp_size, 0, expand)
                dl.num_layers = n_dense
                ms.add_decode_layer(dl)
                dl = moe_b(meta, tp_size, n_dense, expand)
                dl.num_layers = meta.num_hidden_layers - n_dense
                ms.add_decode_layer(dl)
            else:
                ms.add_decode_layer(moe_b(meta, tp_size, 0, expand))
        else:
            for li in range(n):
                ms.add_decode_layer(dense_b(meta, tp_size, li, expand))
        tail = _stream("y_mlp", n - 1, expand) if expand else "y_mlp"
        tail_residual = _stream("y_attn_residual", n - 1, expand) if expand else "y_attn_residual"
        ms.add_lm_head([
            NormLayer("norm_final", [tail, tail_residual], ["y_n", "y_n_residual"], hidden=meta.hidden_size),
            ParallelLmLayer("lm_head", ["y_n"], ["logits"],
                            weight=WeightSpec("lm_head.weight",
                                            [meta.vocab_size, meta.hidden_size]),
                            parallel=ParallelSpec(mode="column",
                                                out_per_card=meta.vocab_size // tp_size)),
            LayerSpec("softmax", ["logits"], ["probs"], kernel="softmax"),
        ])
        return ms


class GLMProfile(GenericProfile):
    """GLM-5 系（glm5/glm5.2 等）：GQA 注意力 + MoE FFN + MTP dense 块。

    层装配复用 generic dense/moe builders；差异在 MTP（num_nextn_predict_layers）：
    MTP 为独立 dense transformer 块（qkv/o + dense FFN + 2 norm），参数计入
    ``mtp`` 组件、单 token 激活为 0（仅在 draft 阶段使用）。
    """
    family = "glm5"

    def generic_model_spec(self, meta: ModelMeta, tp_size: int, expand: bool) -> ModelSpec:
        ms = super().generic_model_spec(meta, tp_size, expand)
        n_mtp = meta.num_nextn_predict_layers
        if n_mtp:
            h = meta.hidden_size
            nh, nkv, hd = (meta.num_attention_heads, meta.num_key_value_heads,
                           meta.head_dim)
            each = ((nh + 2 * nkv) * hd * h + nh * hd * h
                    + 3 * h * meta.intermediate_size + 2 * h)
            w = WeightSpec("mtp.weight", [each], dtype="bf16", kind="mtp")
            w.active_params = 0
            dl = DecodeLayerSpec(name="mtp", layer_type="mtp", num_layers=n_mtp)
            # R21：权重必须挂计算层 —— mtp_block 算子消费尾流并承载公式权重
            mtp_in = (_stream("y_mlp", meta.num_hidden_layers - 1, expand)
                      if expand else "y_mlp")
            dl.add(_KernelLayer("mtp_block", "mtp_block", [mtp_in], ["mtp_out"],
                                weight=[w], attrs={"op_type": "mtp_block"}))
            ms.add_decode_layer(dl)
        return ms
