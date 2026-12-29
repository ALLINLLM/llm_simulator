"""模型执行上下文：一次 forward 的请求、分片及历史长度，输入始终用全局长度。"""
from dataclasses import dataclass

PREFILL, DECODE = 'Prefill', 'Decode'


@dataclass(frozen=True)
class ExecutionContext:
    phase: str
    batch: int
    seq: int           # 普通 GEMM 序长；SGLang 的 Attention 另按 PCP 分片
    kv: int            # 该步可见的 KV 长度
    repeats: int = 1   # 同形 prefill 块按平均 KV 合并
    width: int = 1     # 本轮全局有效查询长度，不含 PCP padding
    pool_batch: int | None = None  # 共享专家池的实际在途请求，排除空闲 DP 槽位
    global_kv: int = 1

    @property
    def prefill(self):
        return self.phase == PREFILL

    @classmethod
    def create(cls, par, *, prefill, batch, width, kv=None, repeats=1, pool_batch=None):
        kv = width if kv is None else kv
        if min(batch, width, kv, repeats) < 1:
            raise ValueError('执行批量、查询长度、KV 长度和重复次数必须为正')
        capacity = batch * (par.ep_dp_size if par else 1)
        if pool_batch is not None and not batch <= pool_batch <= capacity:
            raise ValueError('pool_batch 超出专家池批量范围')
        seq = par.local_query_length(width) if prefill and par and par.framework == 'vllm' else width
        local_kv = kv if prefill or not par else par.kv_rows(kv)
        return cls(PREFILL if prefill else DECODE, batch, seq, local_kv, repeats, width,
                   capacity if pool_batch is None else pool_batch, kv)
