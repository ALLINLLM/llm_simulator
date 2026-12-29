"""层级并行变换：CP 上下文布局、PP 分段与 SP 局部分片。"""
from .context import collectives, execution_layout, prefill_layout
from .pipeline import bind_stage_tensors, partition_stages
from .sequence import SequenceLayout

__all__ = ['collectives', 'execution_layout', 'prefill_layout', 'bind_stage_tensors',
           'partition_stages', 'SequenceLayout']
