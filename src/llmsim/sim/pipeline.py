"""按 chunk、stage 顺序调度，传输占用两端，不额外假设同卡通信与计算重叠。"""
from typing import NamedTuple


class StageTime(NamedTuple):
    matrix: float
    vector: float
    comm: float  # 本段内部通信，不含与下一段的 send/receive
    send: float = 0.0


def critical_path(chunks):
    """返回关键路径上的 (矩阵, 向量, 通信) 时间，与 StageTime 使用同一单位。"""
    ready = []
    for stages in chunks:
        if not ready:
            ready = [(0., 0., 0.)] * len(stages)
        if not stages or len(stages) != len(ready):
            raise ValueError('每个 chunk 需要相同且非空的 PP stage 列表')
        for i, stage in enumerate(stages):
            m, v, c = ready[i]
            done = m + stage.matrix, v + stage.vector, c + stage.comm
            if i + 1 < len(stages):
                # 下游接收端空闲且上游计算完成才可传输；保留较晚前驱的分类贡献。
                m, v, c = max(done, ready[i+1], key=sum)
                done = m, v, c + stage.send
                ready[i+1] = done
            elif stage.send:
                raise ValueError('最后一个 PP stage 不应有 send')
            ready[i] = done
    return ready[-1] if ready else (0., 0., 0.)
