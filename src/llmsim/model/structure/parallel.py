"""模型的 rank 分组、阶段布局和并行合法性；配置解析与搜索均调用此处。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil


class LayoutError(ValueError):
    def __init__(self, reason, message):
        self.reason = reason
        super().__init__(message)


@dataclass
class ParallelConfig:
    """并行切分配置。

    world_size 表示一个 PP stage 的卡数；total_cards 为每副本卡数，不含 DP。
    SP 与 DCP 复用已有 rank。vLLM 的 PCP 扩展 world，SGLang 的注意力 CP 在 TP 内分组。
    """
    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    ep_size: int = 1
    framework: str = 'vllm'
    enable_sp: bool = False
    sp_min_tokens: int = 1
    pcp_size: int = 1
    dcp_size: int = 1

    def __post_init__(self):
        for n in ('tp_size', 'pp_size', 'dp_size', 'ep_size', 'pcp_size', 'dcp_size', 'sp_min_tokens'):
            if getattr(self, n) < 1:
                raise ValueError(f'{n} must be >= 1')
        if self.enable_sp and self.tp_size == 1:
            raise ValueError('SP requires tp_size > 1')
        if self.framework == 'sglang':
            if self.tp_size % self.pcp_size:
                raise ValueError('SGLang: tp_size must be divisible by attn_cp_size')
            if self.pcp_size > 1 and (self.dcp_size > 1 or self.enable_sp):
                raise ValueError('SGLang: 暂不支持同时模拟 prefill CP 与 DCP 或 LayerNorm SP')
        if self.pcp_size == 1 and self.tp_size % self.dcp_size:
            raise ValueError('tp_size must be divisible by dcp_size')
        if self.pcp_size > 1 and self.dcp_size not in (1, self.pcp_size, self.world_size):
            raise ValueError('启用 PCP 时，dcp_size 只能是 1、PCP 或 TP × PCP')
        if self.ep_size not in (1, self.world_size, self.world_size * self.dp_size):
            raise ValueError(f'ep_size={self.ep_size} 必须为 1、world_size={self.world_size} '
                             f'或共享专家池大小 world_size×DP={self.world_size * self.dp_size}')

    def _validate_context(self, meta):
        """按模型校验常规 GQA/MQA 的 KV 副本及 MLA 组合限制。"""
        if max(self.pcp_size, self.dcp_size) == 1:
            return
        self.attention_heads_for(meta.num_attention_heads, prefill=True)
        if self.framework == 'sglang' and self.pcp_size > 1 and meta.model_type in ('qwen2', 'llama'):
            raise ValueError('不支持该模型的 SGLang PCP：普通 TP 投影不能假设使用 attn_tp 分组')
        mla = bool(meta.kv_lora_rank) or meta.arch_family in ('deepseek_v4', 'deepseek_v41')
        if self.framework == 'vllm' and self.pcp_size > 1:
            if not mla:
                raise ValueError('vLLM PCP 仅支持兼容的 MLA 模型')
            if self.dcp_size > 1 and not meta.index_topk:
                raise ValueError('vLLM PCP + DCP 需要支持组合模式的稀疏 MLA 模型')
        if not mla and self.dcp_size > 1:
            kv = meta.num_key_value_heads
            if (self.tp_size % kv or self.tp_size // kv < self.dcp_size
                    or meta.num_attention_heads % (kv * self.dcp_size)):
                raise ValueError(f'DCP={self.dcp_size} 无法切分 TP={self.tp_size} 下的 {kv} 个 KV 头；'
                                 '需要足够的 KV 副本且每组查询头数可整除 DCP')

    @property
    def sp_size(self) -> int:
        return self.tp_size if self.enable_sp else 1

    def sp_size_for(self, *, prefill: bool, tokens: int) -> int:
        # 不够一个分组或不能整分时，保守回退到普通 TP，不假设框架已做 padding。
        if (self.framework == 'sglang' and not prefill) or tokens < self.sp_min_tokens or tokens % self.sp_size:
            return 1
        return self.sp_size

    def cp_mode_for(self, *, prefill: bool) -> str:
        if prefill:
            return 'pcp' if self.pcp_size > 1 else 'none'
        return 'dcp' if self.dcp_size > 1 else 'none'

    @property
    def attention_tp_size(self) -> int:
        """Attention TP 组宽。SGLang 在 TP 内划分 PCP；这里不模拟独立的 Attention DP。"""
        return self.tp_size // self.pcp_size if self.framework == 'sglang' else self.tp_size

    def local_query_length(self, width: int) -> int:
        """Prefill 单卡查询长度（最长 rank）；vLLM 双向分块，SGLang 按请求补齐。"""
        pcp = self.pcp_size
        if pcp == 1 or self.framework == 'sglang':
            return ceil(width / pcp)
        chunk = ceil(width / (2 * pcp))
        if self.dcp_size > 1 and (2 * pcp - 1) * chunk >= width:
            return width  # 组合模式会产生空段时复制短请求
        return min(2 * chunk, max(chunk, width - (pcp - 1) * chunk))

    @property
    def dcp_tp_group_size(self) -> int:
        """一个 DCP 组覆盖的不同 TP 位置数，即非复制 Q 路径的收集组宽。"""
        # vLLM 组合模式先覆盖 PCP 轴；只跨 PCP 时各 rank 已持有相同的 Q 头。
        return max(1, self.dcp_size // self.pcp_size)

    @property
    def decode_head_parallel_size(self) -> int:
        """Decode Attention 的逻辑 Q 头切分度，不用于切分投影或 FFN 权重。"""
        return self.attention_tp_size // self.dcp_tp_group_size

    def attention_heads_for(self, num_heads: int, *, prefill: bool) -> int:
        """从全局 Q 头数直接得到本阶段 Attention 的本地头数，不对 TP 分片再除一次。"""
        width = self.attention_tp_size if prefill else self.decode_head_parallel_size
        if num_heads % width:
            raise ValueError(f'num_attention_heads={num_heads} must be divisible by head parallel size={width}')
        return num_heads // width

    @staticmethod
    def required_cards(framework, tp, pp, pcp):
        """未校验候选的物理预算，不依赖逻辑 DCP/SP 分组是否合法。"""
        return tp * pp * (pcp if framework == 'vllm' else 1)

    @property
    def world_size(self) -> int:
        return self.required_cards(self.framework, self.tp_size, 1, self.pcp_size)

    @property
    def total_cards(self) -> int:
        return self.world_size * self.pp_size   # dp replicates the whole model

    @property
    def ep_dp_size(self) -> int:
        """一个专家池覆盖的 DP 副本数。EP 复用现有卡，不改变部署总卡数。"""
        return self.dp_size if self.ep_size > self.world_size else 1

    def expert_pool_batch(self, batch: int, requests: int) -> int:
        """同一专家池实际参与本步的请求数；本地最大批量不代表所有槽位都有效。"""
        return min(requests, batch * self.ep_dp_size)

    @property
    def ep_enabled(self) -> bool:
        return self.ep_size > 1

    def kv_rows(self, length: int) -> int:
        """缓存由最长 rank 确定本地长度；只能对全局长度调用一次。"""
        return ceil(length / self.dcp_size)

    @classmethod
    def candidate(cls, fw, *, tp, pp, pcp, dcp, max_len, dp=1):
        """拓扑变化时保留 EP 范围，不将基线的固定 EP 宽度套在其他 TP 上。"""
        par = cls(tp_size=tp, pp_size=pp, dp_size=dp, pcp_size=pcp, dcp_size=dcp,
                  framework=fw.framework, enable_sp=fw.enable_sp)
        ep = par.world_size if fw.parallel.ep_enabled else 1
        if fw.parallel.ep_dp_size > 1:
            ep *= dp
        return replace(fw, tp_size=tp, pp_size=pp, dp_size=dp, ep_size=ep,
                       pcp_size=pcp, dcp_size=dcp, max_model_len=max_len)


def validate_parallel(meta, par):
    """模型约束的共同入口，拒绝原因可由 Search 原样统计。"""
    if par.pp_size > meta.num_hidden_layers:
        raise LayoutError('topology_budget', 'PP 段数超过模型层数')
    width = par.attention_tp_size
    kv = meta.num_key_value_heads or 1
    if (meta.hidden_size % par.tp_size or meta.intermediate_size % par.tp_size
            or meta.num_attention_heads % width
            or (not meta.kv_lora_rank and kv % width and width % kv)):
        raise LayoutError('tp_divisibility', 'TP 与模型的 hidden、FFN 或 Q/KV 头数不兼容')
    if meta.arch_family in ('deepseek_v4', 'deepseek_v41'):
        groups = meta.o_groups or 1
        if groups % width or meta.num_attention_heads % groups:
            raise LayoutError('tp_divisibility', 'V4 分组投影与 Attention TP 不兼容')
    experts = meta.num_experts or meta.n_routed_experts
    if par.ep_enabled and (not experts or experts % par.ep_size):
        raise LayoutError('ep_divisibility', '路由专家数必须可被 EP 组宽整分')
    par._validate_context(meta)
