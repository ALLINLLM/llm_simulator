"""config.json → ModelMeta 解析层。

把 HF 风格的架构超参（含各家别名键）归一为建模全流程共用的 ModelMeta：
后续 profile 选择、ModelSpec 装配、权重 dtype 决策均以此为准。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from ..comm.quant import DTYPE_BYTES, QuantSpec
from .stats import WeightStats
if TYPE_CHECKING:
    from .models.base import ArchProfile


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


@dataclass
class ModelMeta:
    """模型的建模视图：结构超参 + MoE/MLA/V4 等非标架构扩展字段 + QuantSpec。

    除通用 dense 字段外，其余可选字段按需由各 ArchProfile.extract 填充
    （DeepSeek MLA 的 qk_rope/v_head_dim、V4 的 indexer/mhc、MoE 专家数等），
    未出现的架构保持默认值即可。
    """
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
    # n_params: int = 0
    config_path: str = ""
    arch_family: str = "generic"
    quant: QuantSpec = field(default_factory=QuantSpec)
    # weight_stats: WeightStats | None = None
    kv_lora_rank: int | None = None
    q_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = 64
    v_head_dim: int | None = None
    n_routed_experts: int | None = None
    first_k_dense_replace: int = 0
    num_nextn_predict_layers: int = 0
    index_topk: int | None = None
    index_n_heads: int | None = None
    index_head_dim: int | None = None
    layer_types: list[str] = field(default_factory=list)
    mlp_layer_types: list[str] = field(default_factory=list)
    compress_rates: dict[str, int] = field(default_factory=dict)
    hc_mult: int = 0
    hc_sinkhorn_iters: int = 0
    o_groups: int = 0
    o_lora_rank: int = 0
    sliding_window: int = 0
    expert_dtype: str | None = None
    quant_explicit: bool = False
    reasoning_type: str = ""
    model_profile_cls: ArchProfile | None = None 

    @property
    def is_moe(self) -> bool:
        return self.num_experts is not None and self.num_experts > 0


def dtype_from_config(config: dict) -> str:
    """顶层权重 dtype：有 quantization_config 时跟随量化方法，否则按 torch_dtype 归一。"""
    return QuantSpec.from_config(config).method if config.get("quantization_config") else _base_dtype(config)


def _dtype_keys(name: str) -> list[str]:
    """组件名 → 可能命中的 layer_dtypes[key] 候选键，供决策与显式性共用。"""
    if name == "embed":
        return ["embed"]
    if name == "lm_head":
        return ["lm_head"]
    if "expert" in name:
        return ["experts"]
    if name in ("mla", "attention"):
        return ["attention"]
    if name in ("dense_ffn", "mlp", "layers"):
        return ["mlp"]
    if name in ("indexer", "mhc", "compressor_csa", "compressor_hca", "router"):
        return [name]
    return [name]


def resolve_component_dtype(meta, name: str, quant_default: str) -> str:
    """逐 weight dtype 决策（spec 4.1：fixed 组件恒自身 > layer_dtypes > quant.method）。

    ``quant_default`` 由调用方（profile count/build_graph）传入该组件在无
    layer_dtypes 时的默认 dtype（如 ``quant.method``）。
    """
    q = meta.quant
    keys = _dtype_keys(name)
    hit = next((q.layer_dtypes.get(k) for k in keys if q.layer_dtypes.get(k)), "")
    if "expert" in name:
        # spec 4.1/4.2：expert_dtype 权威（e39e317 语义；expert 组件在
        # 无 layer_dtypes 命中时跟随 expert_dtype，而非运行时 quant）。
        return hit or q.expert_dtype or quant_default
    return hit or quant_default


def dtype_explicit(meta, name: str) -> bool:
    """该组件的 dtype 是否由显式配置（layer_dtypes / expert_dtype）驱动。

    True 的组件在 ``bytes_with_quant`` 中恒以自身 dtype 计
    （spec 4.2 权威语义）；默认路径（无 layer_dtypes）全部 False，
    与历史行为完全一致。
    """
    q = meta.quant
    if any(k in q.layer_dtypes for k in _dtype_keys(name)):
        return True
    if "expert" in name and q.expert_dtype:
        return True
    return False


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
    architecture = archs[0] if isinstance(archs, list) else str(archs)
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

    from .models import get_profile as _get
    profile_cls = _get(config)
    extra: dict[str, Any] = {
        k: int(config[k]) for k in _EXTRA_INT_KEYS if config.get(k) is not None
    }
    # profile extract 的 None 值不覆盖 dataclass 默认（如 V4 无 qk_rope_head_dim
    # 时保留默认 64，避免 builder 除零）
    extra.update({k: v for k, v in profile_cls.extract(config).items()
                  if v is not None})
    quant = QuantSpec.from_config(config)
    meta = ModelMeta(
        architecture=architecture, model_type=model_type,
        num_hidden_layers=vals["num_hidden_layers"], hidden_size=hidden,
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
        intermediate_size=intermediate, vocab_size=vals["vocab_size"],
        max_position_embeddings=max_pos, dtype=quant.method if quant.method != "bf16" else _base_dtype(config),
        num_experts=n_experts, num_experts_per_tok=n_pertok,
        num_shared_experts=shared, moe_intermediate_size=moe_inter,
        config_path=config_path,
        # R1/R1-flash 复用 V3 的 MLA+MoE 结构与权重公式，归入 deepseek_v3 家族
        arch_family="deepseek_v3" if model_type in ("deepseek_r1", "deepseek_r1_flash")
        else (model_type if model_type.startswith("deepseek") else profile_cls.family),
        quant=quant, expert_dtype=quant.expert_dtype,
        reasoning_type=reasoning_type,
        model_profile_cls=profile_cls,
        **extra,
    )
    # meta.weight_stats = profile.count(meta)
    # meta.n_params = int(meta.weight_stats.total_params)
    return meta
