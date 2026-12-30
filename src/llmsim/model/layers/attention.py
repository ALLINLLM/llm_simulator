"""RoPE 和 Attention：投影分组不变，仅阶段视图切换计算头布局。"""
import copy
import math

from ..operators import create_operator
from ..structure.parallel import ParallelConfig
from .core import LayerSpec, ParallelSpec, WeightSpec


class RopeLayer(LayerSpec):
    """旋转位置编码层：预计算 cos/sin 表形如 [max_position, rotary_dim]，
    标记为 buffer（非参数，不计入权重显存统计）。"""

    def __init__(self, name, inputs, outputs, *, head_dim=0, rotary_dim=None, theta=10000.0, max_position_embeddings=0):
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.theta = theta
        self.max_position_embeddings=max_position_embeddings
        self.weight = WeightSpec(name=f"{name}.weight", dims=[self.max_position_embeddings, self.rotary_dim])
        self.weight.buffer = True      # rope 预计算表：非参数张量，不进 weight_stats
        super().__init__(name=name, inputs=inputs, outputs=outputs, weight=self.weight, kernel="rope")


class AttentionLayer(LayerSpec):
    """Attention 的计算布局随阶段变化，投影权重按 Attention TP 分片，DCP 只改变计算布局。"""

    def __init__(self, name, inputs, outputs, *, impl="sdpa", num_heads=0, num_kv_heads=0,
                 head_dim=0, parallel=None, prefill=True, **extra):
        kernel = {"sdpa": "attn", "sliding": "attn", "mla": "attn_mla",
                  "sparse_mla": "sparse_mla"}.get(impl, "attn")
        # sdpa/sliding 拥有独立 v（d_v = head_dim）；mla/sparse 为吸收态（无 v 项）
        if impl in ("sdpa", "sliding"):
            extra.setdefault("v_head_dim", head_dim)
        self.global_heads = num_heads
        self.global_kv_heads = num_kv_heads
        # MLA/sparse Attention keeps only the absorbed K cache; the latent V-like
        # input remains local and must not be routed through KV layout restore.
        extra.setdefault('cache_k_only', impl in ('mla', 'sparse_mla'))
        super().__init__(name=name, inputs=inputs, outputs=outputs,
                         parallel=parallel or ParallelConfig(), kernel=kernel,
                         attrs_extra={"head_dim": head_dim, **extra})
        self.postprocess_headnum_info(prefill=prefill)

    def postprocess_headnum_info(self, *, prefill=True):
        """每次均从全局头数派生；DCP 只切历史位置，不再切 KV 头。"""
        par = self.parallel
        width = par.attention_tp_size if prefill else par.decode_head_parallel_size
        self.parallel_spec = ParallelSpec(world_size=width)
        prefill_heads = par.attention_heads_for(self.global_heads, prefill=True)
        decode_heads = par.attention_heads_for(self.global_heads, prefill=False)
        self.attrs_extra.update(
            num_heads=prefill_heads if prefill else decode_heads,
            num_kv_heads=math.ceil(self.global_kv_heads / par.attention_tp_size),
            projection_num_heads=prefill_heads,
            projection_tp_size=par.attention_tp_size,
            head_parallel_size=width,
            prefill_num_heads=prefill_heads,
            decode_num_heads=decode_heads,
        )

    def for_phase(self, *, prefill, parallel):
        layer = copy.copy(self)
        layer.parallel = parallel or self.parallel
        layer.attrs_extra = dict(self.attrs_extra)
        layer.postprocess_headnum_info(prefill=prefill)
        return layer

    def op_specs(self):
        attn, = super().op_specs()
        factor = self.parallel.attention_tp_size // self.parallel_spec.world_size
        if factor == 1:
            return [attn]
        # 显式表示投影布局 ↔ Attention 布局；绑定执行上下文后由 CP 层替换为通信边。
        local_q = self.inputs[0] + '_attn_local'
        enter = create_operator(self.layer_name + '_in', 'io', [self.inputs[0]], [local_q],
                                {'op_type': 'attention_input_layout', 'head_factor': factor})
        attn.inputs[0] = local_q
        attn.outputs = [self.outputs[0] + '_attn_local']
        leave = create_operator(self.layer_name + '_out', 'io', attn.outputs, list(self.outputs),
                                {'op_type': 'attention_output_layout', 'head_factor': factor})
        return [enter, attn, leave]
