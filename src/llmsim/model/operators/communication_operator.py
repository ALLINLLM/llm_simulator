"""R29：通信算子集中管理。

并行策略 → 通信算子映射：
- TP / SP（SP 与 TP 融合）：column→row 流水内无独立通信；row 并行输出
  **allreduce**；vocab 维并行输出（lm_head）→ **allgather**、embedding
  → **allreduce**
- PP：阶段边界 **send** / **receive**（ArchProfile 按 pp_size 插入）
- EP：专家计算前 **dispatch**（token a2a 分发）、计算后 **combine**（a2a 回聚）
- CP（pcp/dcp）：序列维切分在 compute/memory 层建模（_comm_seconds、KV÷cp），
  不引入逐层通信算子
- DP：整模型副本，无通信算子（吞吐按 dp 并行展开）

通信算子共性：FLOPs=0（非计算）、形状 passthrough（图张量恒全宽，切分经
attrs/ParallelSpec 表达）、ops_dtype 归类 "communication"。
"""
from __future__ import annotations
import copy
import math

from .base_operator import OperatorSpec


class _CommOp(OperatorSpec):
    """通信算子基类：passthrough 形状、零 FLOPs、默认读写访存。"""
    ops_dtype_category = "communication"

    def infer_shapes(self, in_shapes):
        return in_shapes

    def infer_flops(self, in_shapes, ctx=None):
        return 0


class AllReduceOp(_CommOp):
    """TP row 并行输出 / SP / embedding row 的梯度一致性聚合。"""
    kernel: str = "allreduce"


class AllGatherOp(_CommOp):
    """vocab 维并行输出（lm_head logits）按 TP 聚合为全词表。"""
    kernel: str = "allgather"
    def infer_shapes(self, in_shapes):
        communication_ops_axis = self.attrs.get("communication_ops_axis", -1)
        world_size = self.attrs.get("world_size", 1)
        a = in_shapes[0]
        result = copy.deepcopy(a)
        result[communication_ops_axis] = result[communication_ops_axis] * world_size
        
        return [result]


class SendOp(_CommOp):
    """PP 阶段边界：本 stage 激活发送至下一 stage。"""
    kernel: str = "send"


class ReceiveOp(_CommOp):
    """PP 阶段边界：接收上游 stage 激活。"""
    kernel: str = "receive"


class ReduceScatterOp(_CommOp):
    """序列并行（SP）下的 reduce-scatter 变体（预留）。"""
    kernel: str = "reducescatter"
    def infer_shapes(self, in_shapes):
        communication_ops_axis = self.attrs.get("communication_ops_axis", -1)
        world_size = self.attrs.get("world_size", 1)
        a = in_shapes[0]
        result = copy.deepcopy(a)
        result[communication_ops_axis] = math.ceil(result[communication_ops_axis] / world_size)
        
        return [result]
    

class DispatchOp(ReduceScatterOp):
    """EP：按 topk 路由将 token a2a 分发至专家所在卡。"""
    kernel: str = "dispatch"
    def infer_shapes(self, in_shapes):
        # a2a 沿激活主导维收缩（/ep_size）：decode（b>s）收缩 batch 维，
        # prefill 收缩 seq 维——两阶段 token 布局不同
        b, s = self._b_s(in_shapes)
        if b > s:
            self.attrs["communication_ops_axis"] = 0
        else:
            self.attrs["communication_ops_axis"] = 1
        return super().infer_shapes(in_shapes)


class CombineOp(AllGatherOp):
    """EP：专家输出 a2a 回聚并按 topk 权重归约。"""
    kernel: str = "combine"
    def infer_shapes(self, in_shapes):
        # 与 DispatchOp 对称：回聚轴同样按 decode/prefill 选 batch/seq 维
        b, s = self._b_s(in_shapes)
        if b > s:
            self.attrs["communication_ops_axis"] = 0
        else:
            self.attrs["communication_ops_axis"] = 1
        return super().infer_shapes(in_shapes)
    
