from __future__ import annotations

from dataclasses import dataclass

DTYPE_BYTES = {"bf16": 2.0, "fp16": 2.0, "fp32": 4.0, "fp8": 1.0, "int8": 1.0, "int4": 0.5}


def _iget(cfg: dict, *keys, default=None):
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return default


@dataclass
class ModelMeta:
    architecture: str
    model_type: str
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    dtype: str = "bf16"
    num_experts: int | None = None
    num_experts_per_tok: int | None = None
    num_shared_experts: int = 0
    moe_intermediate_size: int | None = None
    n_params: int = 0
    config_path: str = ""

    @property
    def is_moe(self) -> bool:
        return self.num_experts is not None and self.num_experts > 0


def dtype_from_config(config: dict) -> str:
    q = config.get("quantization_config") or {}
    method = (q.get("quant_method") or "").lower()
    if method in ("awq", "gptq", "autoawq"):
        return "int4"
    if method in ("fp8", "fbgemm_fp8"):
        return "fp8"
    if method in ("int8", "bitsandbytes", "smoothquant"):
        return "int8"
    td = (config.get("torch_dtype") or "").lower()
    if td in ("float16", "fp16", "half"):
        return "fp16"
    if "32" in td:
        return "fp32"
    return "bf16"


def extract_model_meta(config: dict, config_path: str = "") -> ModelMeta:
    required = {
        "num_hidden_layers": ("num_hidden_layers", "n_layer"),
        "hidden_size": ("hidden_size", "n_embd", "d_model"),
        "num_attention_heads": ("num_attention_heads", "n_head"),
        "vocab_size": ("vocab_size", "n_vocab"),
    }
    vals: dict = {}
    for field_name, keys in required.items():
        v = _iget(config, *keys)
        if v is None:
            raise ValueError(f"missing required config key for '{field_name}': {keys}")
        vals[field_name] = int(v)

    hidden = vals["hidden_size"]
    heads = vals["num_attention_heads"]
    kv_heads = _iget(config, "num_key_value_heads", "n_head_kv")
    kv_heads = heads if kv_heads is None or int(kv_heads) <= 0 else int(kv_heads)
    head_dim = int(_iget(config, "head_dim", "kv_channels") or (hidden // heads))
    intermediate = int(_iget(config, "intermediate_size", "n_inner") or (hidden * 4))
    max_pos = int(_iget(config, "max_position_embeddings", "n_positions", "seq_length") or 2048)
    archs = config.get("architectures") or [config.get("model_type", "Unknown")]
    architecture = archs[0] if isinstance(archs, list) else str(archs)
    model_type = str(config.get("model_type", architecture.split("For")[0])).lower()

    n_experts = _iget(config, "num_local_experts", "moe_num_experts", "num_experts", "moe_expert_count")
    n_experts = int(n_experts) if n_experts not in (None, 0) else None
    n_pertok = _iget(config, "num_experts_per_tok", "moe_top_k", "top_k")
    n_pertok = int(n_pertok) if n_pertok not in (None, 0) else None
    moe_inter = _iget(config, "moe_intermediate_size", "moe_ffn_dim")
    moe_inter = int(moe_inter) if moe_inter else intermediate
    shared = int(_iget(config, "num_shared_experts") or 0)

    meta = ModelMeta(
        architecture=architecture, model_type=model_type,
        num_hidden_layers=vals["num_hidden_layers"], hidden_size=hidden,
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
        intermediate_size=intermediate, vocab_size=vals["vocab_size"],
        max_position_embeddings=max_pos, dtype=dtype_from_config(config),
        num_experts=n_experts, num_experts_per_tok=n_pertok,
        num_shared_experts=shared, moe_intermediate_size=moe_inter,
        config_path=config_path,
    )
    meta.n_params = estimate_num_params(meta)
    return meta


def estimate_num_params(meta: ModelMeta) -> int:
    h = meta.hidden_size
    ih = meta.intermediate_size
    nh, nkv = meta.num_attention_heads, meta.num_key_value_heads
    kv_ratio = nkv / nh
    attn_per_layer = h * (h + 2 * h * kv_ratio) + h * h
    mlp_per_layer = 3 * h * ih
    if meta.is_moe:
        mi = meta.moe_intermediate_size or ih
        experts = meta.num_experts or 0
        mlp_per_layer = 3 * h * mi * max(experts, 1) + h * max(experts, 1)
        if (meta.num_shared_experts or 0) > 0:
            mlp_per_layer += 3 * h * ih * meta.num_shared_experts
    norm_per_layer = 2 * h
    per_layer = attn_per_layer + mlp_per_layer + norm_per_layer
    total = meta.vocab_size * h + per_layer * meta.num_hidden_layers + h
    return int(total)


def estimate_active_params(meta: ModelMeta) -> int:
    h = meta.hidden_size
    ih = meta.intermediate_size
    nh, nkv = meta.num_attention_heads, meta.num_key_value_heads
    kv_ratio = nkv / nh
    attn_per_layer = h * (h + 2 * h * kv_ratio) + h * h
    norm_per_layer = 2 * h
    if not meta.is_moe:
        per_layer = attn_per_layer + 3 * h * ih + norm_per_layer
        return int(meta.vocab_size * h + per_layer * meta.num_hidden_layers + h)
    mi = meta.moe_intermediate_size or ih
    experts = meta.num_experts or 0
    topk = max(1, min(meta.num_experts_per_tok or 1, experts)) if experts else 1
    per_expert = 3 * h * mi
    router = h * max(experts, 1)
    shared = 3 * h * ih * meta.num_shared_experts if (meta.num_shared_experts or 0) > 0 else 0
    per_layer = attn_per_layer + per_expert * topk + router + shared + norm_per_layer
    return int(meta.vocab_size * h + per_layer * meta.num_hidden_layers + h)
