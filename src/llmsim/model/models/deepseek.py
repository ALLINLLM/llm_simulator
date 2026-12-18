"""DeepSeek 系 profile：V3/V32/V4/V41（MLA 注意力 + MoE FFN 家族）。

四个 profile 共享 DeepSeekProfile 的装配与权重公式，差异集中在两处：
V32 在 MLA KV 之上叠加 indexer（注意力索引）KV；V4/V41 改用分层稀疏注意力
（sliding / compressed / heavily_compressed），KV 按层类型逐层累加。
"""
from __future__ import annotations

from ...comm.quant import DTYPE_BYTES
from ..layers.deepseek_layers import (
    _compressor_params as _ds_compressor_params,
    _v4_schedules,
    build_deepseek_spec,
)
from ..metadata import ModelMeta
from ..modelspec import ModelSpec
from .base import ArchProfile

_V3_TYPES = {"deepseek_v3"}
_V32_TYPES = {"deepseek_v32"}
_V4_TYPES = {"deepseek_v4"}
_V41_TYPES = {"deepseek_v41"}


class DeepSeekProfile(ArchProfile):
    """MLA（多头潜在注意力）基类：KV 只存压缩潜向量 + rope 维度。

    MLA 无独立 K/V 头：每 token 每层只需缓存 kv_lora_rank（压缩潜向量）
    + qk_rope_head_dim（解耦 rope 分量），与注意力头数无关，故 KV 公式
    不含 tp 切分（潜向量所有 TP rank 共享）。
    """

    family = "generic"

    @classmethod
    def for_type(cls, name: str) -> "DeepSeekProfile":
        """按 model_type 名字匹配到具体 V3/V32/V4/V41 子类，默认 V3。"""
        n = name.lower()
        if n in _V32_TYPES or "deepseekv32" in n:
            return V32Profile
        if n in _V41_TYPES or "deepseekv41" in n:
            return V41Profile
        if n in _V4_TYPES or "deepseekv4" in n:
            return V4Profile
        return V3Profile

    @staticmethod
    def extract(config: dict) -> dict:
        """从 config.json 提取 MLA/MoE 建模所需扩展字段（缺项记 None/0）。"""
        return {
            "kv_lora_rank": _int(config, "kv_lora_rank"),
            "q_lora_rank": _int(config, "q_lora_rank"),
            "qk_nope_head_dim": _int(config, "qk_nope_head_dim"),
            "qk_rope_head_dim": _int(config, "qk_rope_head_dim"),
            "v_head_dim": _int(config, "v_head_dim"),
            "n_routed_experts": _int(config, "n_routed_experts", "num_experts"),
            "first_k_dense_replace": _int(config, "first_k_dense_replace", default=0),
            "num_nextn_predict_layers": _int(config, "num_nextn_predict_layers", default=0),
            "index_topk": _int(config, "index_topk"),
            "index_n_heads": _int(config, "index_n_heads"),
            "index_head_dim": _int(config, "index_head_dim"),
            "hc_mult": _int(config, "hc_mult", default=0),
            "o_groups": _int(config, "o_groups", default=0),
            "o_lora_rank": _int(config, "o_lora_rank", default=0),
            "sliding_window": _int(config, "sliding_window", default=0),
            "layer_types": list(config.get("layer_types") or []),
            "mlp_layer_types": list(config.get("mlp_layer_types") or []),
            "compress_rates": dict(config.get("compress_rates") or {}),
            "hc_sinkhorn_iters": _int(config, "hc_sinkhorn_iters", default=0),
        }

    def generic_model_spec(self, meta: ModelMeta, framework_config: "FrameworkConfig", expand: bool) -> ModelSpec:
        # R18：组装与权重承载在 layers.deepseek_layers（registry builders），
        # profile 只保留 family 语义（extract/kv/context 公式）。
        return build_deepseek_spec(meta, framework_config, expand, profile=self)

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        """MLA KV 公式：每层 (kv_lora_rank + qk_rope_head_dim) 字节/token。

        KV 仅在 PP 首个持有 stage 计一次，故除以 pp；TP 不切分潜向量。
        """
        kl = meta.kv_lora_rank or 0
        qr = meta.qk_rope_head_dim or 0
        return (kl + qr) * meta.num_hidden_layers * DTYPE_BYTES[dt] / max(pp, 1)


class V3Profile(DeepSeekProfile):
    family = "deepseek_v3"


class V32Profile(V3Profile):
    family = "deepseek_v32"

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        """V3 MLA KV + V3.2 indexer 缓存（每层 index_head_dim 字节/token）。"""
        base = super().kv_bytes_per_token(meta, dt, tp, pp)
        return base + (meta.index_head_dim or 0) * meta.num_hidden_layers * DTYPE_BYTES[dt] / max(pp, 1)


class V4Profile(V3Profile):
    """DeepSeek V4：放弃 MLA 潜向量缓存，改为分层稀疏注意力。

    三种层类型（config 缺失时按固定节奏合成）：sliding_attention 只看
    sliding_window 内 token；compressed/heavily_compressed_attention 把
    上下文压缩 1/ratio 后 + indexer 维度参与匹配。KV 因此按层逐层累加。
    """

    family = "deepseek_v4"

    @staticmethod
    def extract(config: dict) -> dict:
        # 静态覆写（基类同为 staticmethod；registry 按 class 调用 extract）
        d = DeepSeekProfile.extract(config)
        d["compress_rates"] = {
            "compressed_sparse_attention": int(
                (config.get("compress_rates") or {}).get("compressed_sparse_attention", 4)),
            "heavily_compressed_attention": int(
                (config.get("compress_rates") or {}).get("heavily_compressed_attention", 128)),
        }
        d["hc_sinkhorn_iters"] = _int(config, "hc_sinkhorn_iters", default=20)
        L = _int(config, "num_hidden_layers", default=0) or 0
        layers = list(config.get("layer_types") or [])
        if len(layers) != L:
            layers = ["sliding_attention"] * min(2, L)
            while len(layers) < L:
                layers.append("compressed_sparse_attention")
                if len(layers) < L:
                    layers.append("heavily_compressed_attention")
        mlp = list(config.get("mlp_layer_types") or [])
        if len(mlp) != L:
            mlp = ["hash_moe"] * min(3, L) + ["moe"] * max(0, L - 3)
        d["layer_types"] = layers[:L]
        d["mlp_layer_types"] = mlp[:L]
        return d
    def _schedules(self, meta):
        return _v4_schedules(meta)

    def _compressor_params(self, meta, layer_type: str) -> int:
        return _ds_compressor_params(meta, layer_type)

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        """逐层累加 KV：sliding 存窗口内完整 head_dim；压缩层存 head_dim/ratio。

        压缩层额外叠加 indexer 维度参与稀疏匹配（csa 按 csa 压缩率摊薄）。
        """
        layers, _ = self._schedules(meta)
        hd = meta.head_dim
        total = 0.0
        for lt in layers:
            total += hd
            if lt == "compressed_sparse_attention":
                total += hd / meta.compress_rates["compressed_sparse_attention"]
                total += (meta.index_head_dim or 0) / meta.compress_rates["compressed_sparse_attention"]
            elif lt == "heavily_compressed_attention":
                total += hd / meta.compress_rates["heavily_compressed_attention"]
        return total * DTYPE_BYTES[dt] / max(pp, 1)

    def _effective_context(self, meta, layer_type: str, tokens: int) -> int:
        """该层类型实际参与注意力计算的有效上下文长度（attention FLOPs 用）。"""
        tokens = max(tokens, 0)
        if layer_type == "sliding_attention":
            return min(tokens, meta.sliding_window or tokens)
        if layer_type == "compressed_sparse_attention":
            r = meta.compress_rates.get("compressed_sparse_attention", 4)
            return min(tokens // r, meta.index_topk or tokens)
        r = meta.compress_rates.get("heavily_compressed_attention", 128)
        return tokens // r


class V41Profile(V4Profile):
    """DeepSeek V4.1：V4 稀疏注意力体系 + 更激进的压缩默认值。

    与 V4 的差异仅是**默认调度**（全部可被 config 覆写）：
    - 前缀 sliding 层 2 → 3；
    - compress_rates 默认 csa 4→2、hca 128→256；
    - sliding_window 默认 128→256。
    装配/权重/KV/有效上下文公式完全继承 V4。
    """
    family = "deepseek_v41"

    @staticmethod
    def extract(config: dict) -> dict:
        d = V4Profile.extract(config)
        cr = config.get("compress_rates") or {}
        if cr.get("compressed_sparse_attention") is None:
            d["compress_rates"]["compressed_sparse_attention"] = 2
        if cr.get("heavily_compressed_attention") is None:
            d["compress_rates"]["heavily_compressed_attention"] = 256
        if config.get("sliding_window") is None:
            d["sliding_window"] = 256
        L = _int(config, "num_hidden_layers", default=0) or 0
        if not config.get("layer_types") and L:
            layers = ["sliding_attention"] * min(3, L)
            while len(layers) < L:
                layers.append("compressed_sparse_attention")
                if len(layers) < L:
                    layers.append("heavily_compressed_attention")
            d["layer_types"] = layers[:L]
        return d


def _int(cfg: dict, *keys, default=None):
    """按候选键名顺序取第一个非空值并转 int（兼容新旧 config 字段名）。"""
    for k in keys:
        if cfg.get(k) is not None:
            return int(cfg[k])
    return default
