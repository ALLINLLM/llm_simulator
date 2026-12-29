"""DeepSeek 系 profile：V3/V32/V4/V41（MLA 注意力 + MoE FFN 家族）。

四个 profile 共享 DeepSeekProfile 的装配与权重公式，差异集中在两处：
V32 在 MLA KV 之上叠加 indexer（注意力索引）KV；V4/V41 改用分层稀疏注意力
（sliding / compressed / heavily_compressed），KV 按层类型逐层累加。
"""
from __future__ import annotations

from collections import Counter

from ..metadata.dtypes import DTYPE_BYTES
from ..layers.deepseek import embedding_layers, mtp_layer, output_layers
from ..structure.registry import _layer_registry
from ..metadata.attributes import ModelMeta
from ..structure.spec import ModelSpec
from .base import ArchProfile

class DeepSeekProfile(ArchProfile):
    """MLA（多头潜在注意力）基类：KV 只存压缩潜向量 + rope 维度。

    MLA 无独立 K/V 头：每 token 每层只需缓存 kv_lora_rank（压缩潜向量）
    + qk_rope_head_dim（解耦 rope 分量），与注意力头数无关，故 KV 公式
    不含 tp 切分（潜向量所有 TP rank 共享）。
    """

    family = "generic"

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
        return build_deepseek_spec(meta, framework_config, expand)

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

    sliding_prefix = 2
    default_window = 0
    csa_rate = 4
    hca_rate = 128

    @classmethod
    def extract(cls, config: dict) -> dict:
        """统一规范层调度，建图和 KV 统计直接消费同一份列表。"""
        d = super().extract(config)
        d['compress_rates'] = {
            'compressed_sparse_attention': _int(d['compress_rates'], 'compressed_sparse_attention', default=cls.csa_rate),
            'heavily_compressed_attention': _int(d['compress_rates'], 'heavily_compressed_attention', default=cls.hca_rate),
        }
        d['sliding_window'] = _int(config, 'sliding_window', default=cls.default_window)
        d['hc_sinkhorn_iters'] = _int(config, 'hc_sinkhorn_iters', default=20)
        count = _int(config, 'num_hidden_layers', 'n_layer', default=0)
        if len(d['layer_types']) != count:
            prefix = min(cls.sliding_prefix, count)
            alternating = ('compressed_sparse_attention', 'heavily_compressed_attention')
            d['layer_types'] = ['sliding_attention'] * prefix + [alternating[i % 2] for i in range(count - prefix)]
        if len(d['mlp_layer_types']) != count:
            d['mlp_layer_types'] = ['hash_moe'] * min(3, count) + ['moe'] * max(0, count - 3)
        return d

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        """逐层累加 KV：sliding 存窗口内完整 head_dim；压缩层存 head_dim/ratio。

        压缩层额外叠加 indexer 维度参与稀疏匹配（csa 按 csa 压缩率摊薄）。
        """
        layers = meta.layer_types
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


class V41Profile(V4Profile):
    """DeepSeek V4.1：V4 稀疏注意力体系 + 更激进的压缩默认值。

    与 V4 的差异仅是**默认调度**（全部可被 config 覆写）：
    - 前缀 sliding 层 2 → 3；
    - compress_rates 默认 csa 4→2、hca 128→256；
    - sliding_window 默认 128→256。
    装配/权重/KV/有效上下文公式完全继承 V4。
    """
    family = "deepseek_v41"

    sliding_prefix = 3
    default_window = 256
    csa_rate = 2
    hca_rate = 256


def _int(cfg: dict, *keys, default=None):
    """按候选键名顺序取第一个非空值并转 int（兼容新旧 config 字段名）。"""
    for k in keys:
        if cfg.get(k) is not None:
            return int(cfg[k])
    return default


def _add_v3_layers(ms, meta, parallel, expand, inp_pre) -> list[str]:
    """V3/V32：mla_dense × n_dense + mla_moe × n_sparse（折叠两 spec /
    展开逐层）；返回尾流名。"""
    L = meta.num_hidden_layers
    n_dense = min(meta.first_k_dense_replace or 0, L)
    build_dense = _layer_registry.builder("mla_dense")
    build_moe = _layer_registry.builder("mla_moe")
    tail = inp_pre
    if expand:
        for li in range(L):
            builder = build_dense if li < n_dense else build_moe
            dl, layer_outputs = builder(meta, parallel, li, True, inp=tail)
            ms.add_decode_layer(dl)
            tail = layer_outputs + [inp_pre[-1]]
        return tail[:-1]

    if n_dense:
        dl, layer_outputs = build_dense(meta, parallel, 0, True, inp=tail)
        dl.num_layers = n_dense
        ms.add_decode_layer(dl)
        tail = layer_outputs + [inp_pre[-1]]
    if L - n_dense:
        dl, layer_outputs = build_moe(meta, parallel, 1, True, inp=tail)
        dl.num_layers = L - n_dense
        ms.add_decode_layer(dl)
        tail = layer_outputs + [inp_pre[-1]]
    return tail[:-1]


def _add_v4_layers(ms, meta, parallel, expand, inp_pre) -> list[str]:
    """V4/V4.1：只有注意力和 MLP 调度都相同的层才能共用一个折叠块。"""
    build = _layer_registry.builder("v4_moe")
    tail = inp_pre
    if expand:
        for li in range(len(meta.layer_types)):
            dl, layer_outputs = build(meta, parallel, li, True, li, inp=tail)
            ms.add_decode_layer(dl)
            tail = layer_outputs + tail[-1:]
        return tail[:-1]

    schedule = list(zip(meta.layer_types, meta.mlp_layer_types, strict=True))
    counts = Counter(schedule)
    variants = Counter(attention for attention, _ in counts)
    for li, key in enumerate(schedule):
        repeats = counts.pop(key, 0)  # 用该组合第一次出现的逻辑层构造模板
        if not repeats:
            continue
        dl, layer_outputs = build(meta, parallel, li, False, len(ms.decode_layers), inp=tail,
                                  distinguish_mlp=variants[key[0]] > 1)
        dl.num_layers = repeats
        ms.add_decode_layer(dl)
        tail = layer_outputs + tail[-1:]
    return tail[:-1]


def build_deepseek_spec(meta, framework_config, expand: bool) -> ModelSpec:
    """模型选择主干、重复次数和阶段顺序；Layer 只返回各自的层及输入输出流。"""
    parallel = framework_config.parallel
    spec = ModelSpec(id=meta.architecture or '', architecture=meta.architecture or '',
                     config_path=meta.config_path or '')
    embed = list(embedding_layers(meta, parallel))
    spec.add_embed(embed)
    build = _add_v4_layers if meta.arch_family in ('deepseek_v4', 'deepseek_v41') else _add_v3_layers
    tail = build(spec, meta, parallel, expand, [embed[-1].outputs[0], 'x_pos'])
    if meta.num_nextn_predict_layers:
        spec.add_decode_layer(mtp_layer(meta, tail))
    spec.add_lm_head(list(output_layers(meta, parallel, tail)))
    return spec
