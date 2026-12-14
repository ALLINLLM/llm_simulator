from __future__ import annotations

from abc import ABC, abstractmethod

from ..stats import WeightStats
from ..metadata import DTYPE_BYTES, ModelMeta
from ..modelspec import ModelSpec
from ...config.config import ParallelConfig
from ...graph import Graph


class ArchProfile(ABC):
    family: str = "generic"
    spec: ModelSpec | None = None

    def __init__(self, meta:ModelMeta, framework_conf: "FrameworkConfig", expand: bool = False):
        self.meta = meta
        self.framework_conf = framework_conf
        self.spec = self.generic_model_spec(meta, self.framework_conf.tp_size, expand)
        self.graph = Graph(meta=meta, spec=self.spec,
                            tp_size=framework_conf.tp_size, expanded=expand, num_layers=meta.num_hidden_layers)

    @property
    def weight_stats(self) -> "WeightStats | None":
        """统一权重统计入口（R28）：普通 profile 代理 spec.weight_stats。"""
        return self.spec.weight_stats if self.spec is not None else None
        
    @staticmethod
    def extract(config: dict) -> dict:
        """Return extra ModelMeta field values parsed from config."""
        return {}
    
    def count(self) -> WeightStats:
        """Per-component parameter/dtype/byte accounting."""
        return self.spec.weight_stats

    def active(self, include_embed: bool = True) -> int:
        """Parameters active for one token."""
        s = self.count()
        return s.active_incl_embed if include_embed else s.active_excl_embed

    @abstractmethod
    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        """KV cache bytes per token per sequence (all layers)."""
    
    @abstractmethod    
    def generic_model_spec(self, meta: ModelMeta, tp_size: int, expand: bool) -> ModelSpec:
        """"generic model spec"""

def create_archprofile_obj(meta: "ModelMeta", framework_config: "FrameworkConfig", expand: bool = False):
    """由 meta.model_profile_cls 构造 ArchProfile（spec 权威入口）。"""
    if meta.model_profile_cls is not None:
        return meta.model_profile_cls(meta, framework_config, expand)
    else:
        raise RuntimeError(f"error current meta.model_profile_cls is None !")


class BaseArchProfile(ArchProfile):
    """通用参数化评估 profile（R28）：不做模型结构搭建（spec/graph 恒为 None）。

    仅凭 config.json 超参解析估算：参数量/激活/权重显存（含块量化 scale）、
    标准 GQA KV、FLOPs（matmul=2×激活参数、attention=4·q·kv·nh·hd）。
    适用于尚无专用 profile 的新模型（如 qwen3.8/qwen4/kimi 系列）的快速评估。
    """
    family = "base"

    def __init__(self, meta: ModelMeta, framework_conf: "FrameworkConfig", expand: bool = False):
        self.meta = meta
        self.framework_conf = framework_conf
        self.spec = None
        self.graph = None
        self._weight_stats = self._analytic_weight_stats()

    @property
    def weight_stats(self) -> "WeightStats":
        return self._weight_stats

    def generic_model_spec(self, meta: ModelMeta, tp_size: int, expand: bool) -> ModelSpec:
        return None                       # R28：无结构搭建

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        nkv = max(meta.num_key_value_heads // max(tp, 1), 1)
        return 2.0 * meta.num_hidden_layers * nkv * meta.head_dim * DTYPE_BYTES.get(dt, 2.0) / max(pp, 1)

    # ------------------------------------------------------------------
    # 解析式参数量（与 graph 侧 generic dense/moe 契约同源）
    # ------------------------------------------------------------------
    def _per_layer_attn_params(self, meta) -> int:
        h = meta.hidden_size
        nh, nkv, hd = meta.num_attention_heads, meta.num_key_value_heads, meta.head_dim
        return h * (nh + 2 * nkv) * hd + nh * hd * h + 2 * h      # qkv + o + 2 norm

    def _analytic_weight_stats(self) -> "WeightStats":
        from ..metadata import resolve_component_dtype
        from ..stats import WeightComponent, WeightStats

        meta, q = self.meta, self.meta.quant
        h, vocab = meta.hidden_size, meta.vocab_size
        L = meta.num_hidden_layers
        n_dense = (min(meta.first_k_dense_replace or 0, L) if meta.is_moe else L)
        n_moe = L - n_dense
        mi = meta.moe_intermediate_size or meta.intermediate_size
        E = meta.num_experts or 0
        S = meta.num_shared_experts or 0
        topk = meta.num_experts_per_tok or 1

        def _comp(name, params, kind, active=None):
            dt = resolve_component_dtype(meta, kind,
                                         q.method if kind in ("layers", "routed_experts", "mtp")
                                         else "bf16")
            w = WeightComponent(
                name=name, params=params, dtype=dt,
                bytes=q.bytes_for(params, dt),
                scale_bytes=max(q.bytes_for(params, dt) - params * DTYPE_BYTES.get(dt, 2.0), 0.0),
                active_params=params if active is None else active,
                fixed_dtype=(dt == "bf16" and q.method != "bf16"))
            return w

        comps = [_comp("embed", vocab * h, "embed")]
        attn_total = self._per_layer_attn_params(meta) * L
        comps.append(_comp("layers", attn_total, "layers"))
        # FFN：dense 模型全层 dense mlp；MoE 模型 dense 前缀 n_dense + MoE 层
        comps.append(_comp("layers", 3 * h * meta.intermediate_size * n_dense, "layers"))
        if n_moe and E:
            comps.append(_comp("layers", h * E * n_moe, "layers"))          # router
            comps.append(_comp("routed_experts", (E + S) * 3 * h * mi * n_moe,
                               "routed_experts",
                               active=(topk + S) * 3 * h * mi * n_moe))
        if meta.num_nextn_predict_layers:
            mtp_each = self._per_layer_attn_params(meta) + 3 * h * meta.intermediate_size + 2 * h
            comps.append(_comp("mtp", mtp_each * meta.num_nextn_predict_layers, "mtp",
                               active=0))
        comps.append(_comp("lm_head", vocab * h, "lm_head"))
        return WeightStats.build(comps, mtp_names=("mtp",), embed_params=vocab * h)

    # ------------------------------------------------------------------
    # 解析式 FLOPs（对齐 graph 驱动口径：matmul/attention ÷tp、experts ÷ep）
    # ------------------------------------------------------------------
    def estimate_flops(self, tokens: int, kv_len: int | None = None,
                       tp: int = 1, ep: int = 1, attention_coef: float = 1.0) -> float:
        """单 request 单卡 FLOPs。kv_len 给定 → decode 单 token 口径。"""
        tp, ep = max(int(tp), 1), max(int(ep), 1)
        meta = self.meta
        ws = self._weight_stats
        experts_active = sum(c.active_params for c in ws.components
                             if c.name == "routed_experts")
        dense_active = ws.active_excl_embed - experts_active
        lm = next((c.params for c in ws.components if c.name == "lm_head"), 0)
        matmul_per_token = 2.0 * (dense_active + lm) + 2.0 * experts_active / ep
        s = max(int(tokens), 1)
        kv = int(kv_len) if kv_len else s
        q_pos = 1 if kv_len else s
        attn = (meta.num_hidden_layers * 4.0 * q_pos * kv
                * meta.num_attention_heads * meta.head_dim * attention_coef)
        if kv_len:
            return matmul_per_token + attn / tp
        return matmul_per_token * s + attn / tp
