"""config.json → ModelMeta 解析层。

把 HF 风格的架构超参（含各家别名键）归一为建模全流程共用的 ModelMeta：
后续 profile 选择、ModelSpec 装配、权重 dtype 决策均以此为准。
"""
from __future__ import annotations

from typing import Any

from .quant import QuantSpec
from .attributes import ModelMeta


def _iget(cfg: dict, *keys, default=None):
    """按候选键序取第一个非 None 值（兼容 GPT-2 / HF / 各厂商配置别名）。"""
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return default


_EXTRA_INT_KEYS = (
    "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
    "v_head_dim", "n_routed_experts", "first_k_dense_replace",
    "num_nextn_predict_layers", "index_topk", "index_n_heads", "index_head_dim",
    "hc_mult", "hc_sinkhorn_iters", "o_groups", "o_lora_rank", "sliding_window",
)


def dtype_from_config(config: dict) -> str:
    """顶层权重 dtype：有 quantization_config 时跟随量化方法，否则按 torch_dtype 归一。"""
    return QuantSpec.from_config(config).method if config.get("quantization_config") else _base_dtype(config)


def _base_dtype(config: dict) -> str:
    """torch_dtype/dtype → 建模三分类（fp16/fp32/bf16），未识别一律回退 bf16
    （现代 LLM checkpoint 默认即 bf16）。"""
    td = str(config.get("torch_dtype") or config.get("dtype") or "").lower()
    if td in ("float16", "fp16", "half"):
        return "fp16"
    if "32" in td:
        return "fp32"
    return "bf16"


def _reasoning_override(config: dict) -> str:
    """显式 reasoning/reasoning_type 字段优先，未声明时由 extract_model_meta 推断。"""
    for k in ("reasoning", "reasoning_type"):
        v = config.get(k)
        if isinstance(v, str) and v.strip():
            return v.lower()
    return ""


def extract_model_meta(config: dict, config_path: str = "") -> ModelMeta:
    """config.json 字典 → ModelMeta（建模流水线的入口）。

    缺必需键直接抛错；可选键（MoE/MLA/V4 扩展、quantization_config）缺失时
    回退到通用默认（如 intermediate = 4×hidden、head_dim = hidden/heads），
    并委托 registry 选出的 ArchProfile.extract 填充架构特有字段。
    """
    required = {
        "num_hidden_layers": ("num_hidden_layers", "n_layer"),
        "hidden_size": ("hidden_size", "n_embd", "d_model"),
        "num_attention_heads": ("num_attention_heads", "n_head"),
        "vocab_size": ("vocab_size", "n_vocab"),
    }
    vals: dict[str, int] = {}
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
    architecture = archs[0] if isinstance(archs, (list, tuple)) else str(archs)
    # model_type 缺省时从 "XxxForCausalLM" 类名截取前缀（如 QWen2ForCausalLM → qwen2）
    model_type = str(config.get("model_type", architecture.split("For")[0])).lower()

    arch_l = architecture.lower()
    rt = _reasoning_override(config)
    if not rt and ("deepseek_r1" in model_type or "deepseekr1" in arch_l):
        rt = "r1_flash" if "flash" in model_type else "r1"
    reasoning_type = rt

    n_experts = _iget(config, "num_local_experts", "moe_num_experts", "num_experts",
                      "moe_expert_count", "n_routed_experts")
    n_experts = int(n_experts) if n_experts not in (None, 0) else None
    n_pertok = _iget(config, "num_experts_per_tok", "moe_top_k", "top_k")
    n_pertok = int(n_pertok) if n_pertok not in (None, 0) else None
    moe_inter = _iget(config, "moe_intermediate_size", "moe_ffn_dim")
    # MoE 专家 FFN 宽度通常小于 dense FFN，未声明时沿用 dense intermediate
    moe_inter = int(moe_inter) if moe_inter else intermediate
    shared = int(_iget(config, "n_shared_experts", "num_shared_experts") or 0)

    from ..models import get_profile
    profile_cls = get_profile(config)
    extra: dict[str, Any] = {
        k: int(config[k]) for k in _EXTRA_INT_KEYS if config.get(k) is not None
    }
    # profile extract 的 None 值不覆盖 dataclass 默认（如 V4 无 qk_rope_head_dim
    # 时保留默认 64，避免 builder 除零）
    extra.update({k: v for k, v in profile_cls.extract(config).items()
                  if v is not None})
    quant = QuantSpec.from_config(config)
    return ModelMeta(
        architecture=architecture, model_type=model_type,
        num_hidden_layers=vals["num_hidden_layers"], hidden_size=hidden,
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
        intermediate_size=intermediate, vocab_size=vals["vocab_size"],
        max_position_embeddings=max_pos, dtype=quant.method if quant.method != "bf16" else _base_dtype(config),
        num_experts=n_experts, num_experts_per_tok=n_pertok,
        num_shared_experts=shared, moe_intermediate_size=moe_inter,
        config_path=config_path,
        arch_family=profile_cls.family,
        quant=quant, expert_dtype=quant.expert_dtype,
        reasoning_type=reasoning_type,
        model_profile_cls=profile_cls,
        **extra,
    )
