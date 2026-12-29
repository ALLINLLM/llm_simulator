"""R29：通信算子集中管理。

并行策略 → 通信算子映射：
- TP / SP：可选 SP 复用 TP 组，在模型层中用 RS → Norm → AG 替换匹配的 AR → Norm。普通 row 并行输出
  **allreduce**；vocab 维并行输出（lm_head）→ **allgather**、embedding
  → **allreduce**
- PP：阶段边界 **send** / **receive**（ArchProfile 按 pp_size 插入）
- EP：专家计算前 **dispatch**（token a2a 分发）、计算后 **combine**（a2a 回聚）
- CP：由模型上下文层装配缓存、索引、采样和 Attention 的集合通信。
- DP：分摊请求；共享专家池时跨副本通信由 Dispatch / Combine 表达

infer_memory 统计本地 HBM 读写，infer_traffic 统计每次调用的单卡链路字节。
两端各自建模，跨 stage 的去重只用于整条路径的汇总。
"""
from __future__ import annotations
import copy
import math

from abc import abstractmethod

from .base_operator import OperatorSpec
from ..metadata.dtypes import DTYPE_BYTES


def _payload_bytes(shapes, dtypes):
    return sum(math.prod(shape) * DTYPE_BYTES.get(dtype, 2.0)
               for shape, dtype in zip(shapes, dtypes, strict=True) if shape)


class CommOp(OperatorSpec):
    """通信算子：默认形状不变，无浮点计算，链路流量由具体通信模式决定。"""
    ops_dtype_category = "communication"

    @property
    def remote_fraction(self):
        n = max(1, int(self.attrs.get('world_size', 1)))
        return (n - 1) / n

    @abstractmethod
    def infer_traffic(self, in_shapes, in_dtypes, out_shapes, out_dtypes) -> float:
        """本端一次调用需要传输的字节数，不含折叠层数、重复块数和启动延迟。"""

    def infer_memory(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        if self.attrs.get('context_parallel'):
            return 0  # CP 沿用仅计互联的假设，缓存读写由相邻计算算子计费。
        return super().infer_memory(in_shapes, in_dtypes, out_shapes, out_dtypes)

    def infer_shapes(self, in_shapes):
        return in_shapes[:1] if self.attrs.get('context_parallel') else in_shapes

    def infer_flops(self, in_shapes, ctx=None):
        return 0


class AllReduceOp(CommOp):
    """TP row 并行输出 / SP / embedding row 的梯度一致性聚合。"""
    kernel: str = "allreduce"

    def infer_traffic(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        # Ring: ReduceScatter + AllGather。
        if self.attrs.get('context_parallel'):
            return 2 * _payload_bytes(in_shapes[:1], in_dtypes[:1]) * self.remote_fraction
        return 2 * _payload_bytes(in_shapes, in_dtypes) * self.remote_fraction


class AllGatherOp(CommOp):
    """vocab 维并行输出（lm_head logits）按 TP 聚合为全词表。"""
    kernel: str = "allgather"

    def infer_traffic(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        if 'valid_length' in self.attrs:
            return _payload_bytes(in_shapes, in_dtypes) * (self.attrs['world_size'] - 1)
        return _payload_bytes(out_shapes, out_dtypes) * self.remote_fraction

    def infer_shapes(self, in_shapes):
        communication_ops_axis = self.attrs.get("communication_ops_axis", -1)
        world_size = self.attrs.get("world_size", 1)
        a = in_shapes[0]
        result = copy.deepcopy(a)
        if 'sp_size' in self.attrs:
            b, s = self.attrs['token_shape']
            if a[0] * a[1] * world_size != b * s:
                raise ValueError('SP AllGather 无法恢复原始 token 布局')
            return [[b, s, *a[2:]]]
        result[communication_ops_axis] = self.attrs.get('valid_length', result[communication_ops_axis] * world_size)
        
        return [result]


class SendOp(CommOp):
    """PP 发送端：从本地 HBM 读取激活，输出为链路上的中转张量。"""
    kernel: str = "send"

    def infer_traffic(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        return _payload_bytes(in_shapes, in_dtypes)

    def infer_memory(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        self._add_shape_dtype_info(in_shapes, in_dtypes, out_shapes, out_dtypes)
        return self.infer_traffic(in_shapes, in_dtypes, out_shapes, out_dtypes)


class ReceiveOp(CommOp):
    """PP 接收端：从链路接收激活，写入本地 HBM。"""
    kernel: str = "receive"

    def infer_traffic(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        return _payload_bytes(out_shapes, out_dtypes)

    def infer_memory(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        self._add_shape_dtype_info(in_shapes, in_dtypes, out_shapes, out_dtypes)
        return self.infer_traffic(in_shapes, in_dtypes, out_shapes, out_dtypes)


class ReduceScatterOp(CommOp):
    """普通按轴分片；LayerNorm SP 按展平后的 token 分片。"""
    kernel: str = "reducescatter"

    def infer_traffic(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        if self.attrs.get('context_parallel'):
            return _payload_bytes(in_shapes[:1], in_dtypes[:1]) * self.remote_fraction
        return _payload_bytes(in_shapes, in_dtypes) * self.remote_fraction

    def infer_shapes(self, in_shapes):
        communication_ops_axis = self.attrs.get("communication_ops_axis", -1)
        world_size = self.attrs.get("world_size", 1)
        a = in_shapes[0]
        result = copy.deepcopy(a)
        if 'sp_size' in self.attrs:
            tokens = a[0] * a[1]
            if tokens % world_size:
                raise ValueError('SP ReduceScatter 的 token 数必须可整分')
            return [[1, tokens // world_size, *a[2:]]]
        result[communication_ops_axis] = math.ceil(result[communication_ops_axis] / world_size)
        
        return [result]
    

class _ExpertExchange:
    """按均衡路由后单卡的有效对数计链路字节，排除索引和缓冲区补齐。"""

    def infer_traffic(self, in_shapes, in_dtypes, out_shapes, out_dtypes):
        pairs = self.attrs.get('effective_pairs')
        if pairs is None:
            pairs = math.prod(in_shapes[0][:-1])
        return pairs * in_shapes[0][-1] * DTYPE_BYTES[in_dtypes[0]] * self.remote_fraction


class DispatchOp(_ExpertExchange, CommOp):
    """将 [B,S,TopK,H] 分发为 [allocated_pairs,H]；计算用有效对数而非补齐行数。"""
    kernel = 'dispatch'

    def bind_runtime(self, tensors, step):
        super().bind_runtime(tensors, step)
        if step is not None:
            self.attrs['pool_batch'] = step.pool_batch

    def output_load(self, name, shape, step):
        from .expert_load import ExpertLoad
        if self.attrs.get('num_experts'):
            return ExpertLoad.from_routing(self.attrs, step.pool_batch * step.width,
                                           ep_size=self.attrs['world_size'], pairs=self.attrs['effective_pairs'])

    def infer_shapes(self, in_shapes):
        x = in_shapes[0]
        if len(in_shapes) == 1:
            return [list(x)]
        batch, seq, topk = in_shapes[1]
        if list(x[:-1]) != [batch, seq, topk]:
            raise ValueError('Dispatch 激活与路由索引形状不一致')
        # 调度器给出全池实际在途请求数，不把 DP 数作为专家计算倍数。
        pool_batch = self.attrs.get('pool_batch', batch)
        pairs = pool_batch * seq * topk * self.attrs.get('pcp_size', 1)
        effective = pairs / self.attrs.get('world_size', 1)
        self.attrs.update(effective_pairs=effective, allocated_pairs=math.ceil(effective))
        return [[self.attrs['allocated_pairs'], x[-1]]]


class CombineOp(_ExpertExchange, CommOp):
    """按原始路由索引恢复请求布局，后续 moe_reduce 再归约 TopK。"""
    kernel = 'combine'

    def infer_shapes(self, in_shapes):
        if len(in_shapes) == 1:
            return [list(in_shapes[0])]
        return [[*in_shapes[1], in_shapes[0][-1]]]
