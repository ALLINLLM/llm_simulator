"""一次路由的单卡均值。常驻槽位、命中专家、任务对与打包容量不是同一个量。"""
from dataclasses import dataclass
from math import ceil, expm1, log1p


def expected_active_experts(num_experts: int, topk: int, tokens: int) -> float:
    """每个 token 等概率无放回选 topk 个专家，不同 token 独立。"""
    if tokens < 0 or not 0 <= topk <= num_experts:
        raise ValueError('需要 tokens >= 0 且 0 <= topk <= num_experts')
    if not tokens or not topk:
        return 0.0
    if topk == num_experts or tokens == 1:
        return float(topk)
    return -num_experts * expm1(tokens * log1p(-topk / num_experts))


@dataclass(frozen=True)
class ExpertLoad:
    # pool_tokens：专家池中的 token 数量
    # resident_experts：本卡常驻的专家槽位数
    # active_routed_experts：预计命中的路由专家数
    # active_shared_experts：命中的共享专家数
    # effective_pairs：有效 Token-Expert 对数量
    # allocated_pairs：实际分配的整数缓冲区行数
    # weight_read_ratio：专家权重读取比例
    # bind_runtime() 就是把这些运行时信息从路由输出张量传给后面的专家 GEMM。

    pool_tokens: int
    resident_experts: int
    active_routed_experts: float
    active_shared_experts: float
    effective_pairs: float

    @classmethod
    def uniform(cls, num_experts: int, topk: int, shared: int, pool_tokens: int,
                ep_size: int = 1, *, effective_pairs: float | None = None,
                resident_experts: int | None = None) -> 'ExpertLoad':
        """融合共享专家每次非空调用必命中。EP 按 rank 取均值，补齐槽位不命中。"""
        if ep_size < 1 or shared < 0:
            raise ValueError('需要 ep_size >= 1 且 shared >= 0')
        hits = expected_active_experts(num_experts, topk, pool_tokens)
        if effective_pairs is None:
            effective_pairs = pool_tokens * (topk + shared) / ep_size
        # 图模型以实际权重首轴为准，不能把 EP 的补齐槽位当成可路由专家。
        if resident_experts is None:
            resident_experts = ceil((num_experts + shared) / ep_size)
        return cls(pool_tokens, resident_experts, hits / ep_size,
                   shared / ep_size if pool_tokens else 0.0, effective_pairs)

    @classmethod
    def from_routing(cls, attrs, tokens, *, ep_size=1, pairs=None):
        return cls.uniform(attrs['num_experts'], attrs['num_experts_per_tok'],
                           attrs['num_shared_experts'] if attrs['fused'] else 0,
                           tokens, ep_size, effective_pairs=pairs,
                           resident_experts=attrs['resident_experts'])

    @property
    def allocated_pairs(self) -> int:
        return ceil(self.effective_pairs)

    @property
    def active_experts(self) -> float:
        return self.active_routed_experts + self.active_shared_experts

    @property
    def weight_read_ratio(self) -> float:
        return self.active_experts / self.resident_experts if self.resident_experts else 0.0

    def as_attrs(self) -> dict:
        return dict(pool_tokens=self.pool_tokens, resident_experts=self.resident_experts,
                    active_routed_experts=self.active_routed_experts,
                    active_shared_experts=self.active_shared_experts,
                    active_experts=self.active_experts, weight_read_ratio=self.weight_read_ratio,
                    effective_pairs=self.effective_pairs, allocated_pairs=self.allocated_pairs)
