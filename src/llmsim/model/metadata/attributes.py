"""模型、层和 IR 共用的元数据。这里不加载或选择架构。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .quant import QuantSpec

if TYPE_CHECKING:
    from ..models.base import ArchProfile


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
    config_path: str = ""
    arch_family: str = "generic"
    quant: QuantSpec = field(default_factory=QuantSpec)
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
    model_profile_cls: type[ArchProfile] | None = None

    @property
    def is_moe(self) -> bool:
        return self.num_experts is not None and self.num_experts > 0
