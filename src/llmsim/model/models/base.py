"""ArchProfile 抽象基类与解析式评估 profile。

ArchProfile 定义架构建模的统一契约：generic_model_spec 装配计算图 spec、
kv_bytes_per_token 给出每 token KV 显存、weight_stats 统一权重统计。
BaseArchProfile 是不做结构搭建的解析式兜底，仅凭 config.json 超参按公式
估算参数量/激活/权重显存/FLOPs，用于尚无专用 profile 的新模型。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace

from ..statistics.weights import WeightStats
from ..metadata.dtypes import DTYPE_BYTES
from ..metadata.attributes import ModelMeta
from ..structure.spec import ModelSpec
from ..structure.parallel import validate_parallel
from ..structure.ir import Graph
from ..execution import DECODE, PREFILL, PhaseModel
from ..layers.moe import MixtureOfExpertsLayer
from ..operators.expert_load import ExpertLoad


class ArchProfile(ABC):
    """架构 profile 基类：一个 family = 一套 spec 装配 + 阶段模型 + KV/权重/FLOPs 公式。

    子类职责：generic_model_spec 把 meta 超参装配成 ModelSpec（计算图 IR 的
    模型侧来源），由其在构造阶段物化 Prefill/Decode PhaseModel；
    kv_bytes_per_token 实现该架构的 KV cache 公式（普通 MHA/GQA 与 DeepSeek
    MLA 系差异极大，故为抽象方法）。
    """

    family: str = "generic"
    spec: ModelSpec | None = None
    validate_parallel = staticmethod(validate_parallel)

    def __init__(self, meta:ModelMeta, framework_conf: "FrameworkConfig", expand: bool = False):
        self.meta = meta
        self.framework_conf = framework_conf
        self.phase_models = self._build_phase_models(meta, framework_conf, expand)
        # graph/spec 保留为模型层的 Prefill 视图，生产消费者使用 phase_models。
        prefill_model = self.phase_models[PREFILL]
        self.spec = prefill_model.graph.spec if prefill_model.graph is not None else None
        self.graph = prefill_model.graph

    def _build_phase_models(self, meta, framework_conf, expand):
        """在 ArchProfile 构造阶段按各自并行配置物化两个阶段模型。"""
        models = {}
        for phase in (PREFILL, DECODE):
            phase_framework = framework_conf.phase_config(prefill=phase == PREFILL)
            phase_parallel = phase_framework.parallel
            self.validate_parallel(meta, phase_parallel)
            raw_spec = self.generic_model_spec(meta, phase_framework, expand)
            # builder 先按阶段并行切权重，再物化 Attention/CP 的阶段拓扑。
            spec = raw_spec.for_phase(
                phase=phase,
                parallel=phase_parallel,
            ) if raw_spec is not None else None
            # PP 边界和权重分片必须使用当前阶段的 TP/PP/EP。
            if phase_parallel.pp_size > 1 and spec is not None:
                from ..layers.parallel.pipeline import partition_stages
                partition_stages(spec, phase_parallel.pp_size, expand)
            graph = Graph(
                meta=meta,
                spec=spec,
                tp_size=phase_parallel.tp_size,
                expanded=expand,
                num_layers=meta.num_hidden_layers,
                phase=phase,
            ) if spec is not None else None
            models[phase] = PhaseModel(phase, graph)
        return models

    def phase_model(self, phase: str) -> PhaseModel:
        return self.phase_models[phase]

    @property
    def weight_stats(self) -> "WeightStats | None":
        """统一权重统计入口（R28）：普通 profile 代理 spec.weight_stats。"""
        return self.spec.weight_stats if self.spec is not None else None
        
    @staticmethod
    def extract(config: dict) -> dict:
        """Return extra ModelMeta field values parsed from config."""
        return {}
    
    def prepare(self, step):
        """在对应阶段模型上用首个真实批次完成形状推导。"""
        return self.phase_model(step.phase).prepare(step)

    def request_kv_bytes(self, quant, tokens):
        """PD 迁移的是整条请求的 KV，而非某一个 TP 或 PP 分片。"""
        return self.kv_bytes_per_token(self.meta, quant, 1, pp=1) * tokens

    def _phase_graph_for_parallel(self, par):
        for phase_model in self.phase_models.values():
            graph = phase_model.graph
            if graph is not None and graph.spec.parallel == par:
                return graph
        return self.graph

    def local_weight_bytes(self, quant, par):
        """按对应阶段已切分的权重返回单阶段本地字节数。"""
        graph = self._phase_graph_for_parallel(par)
        if graph is None:
            raise ValueError('图模型缺少阶段图')
        graph.validate_weight_layout(par)
        stats = graph.spec.weight_stats
        return stats.bytes_with_quant(quant, local=True)

    def active_weight_bytes(self, quant, par, pool_tokens: int) -> float:
        """模型级 Decode 读量：从对应阶段本地常驻量扣除未命中的专家权重。"""
        total = self.local_weight_bytes(quant, par)
        if not self.meta.is_moe:
            return total
        graph = self._phase_graph_for_parallel(par)
        stats = graph.spec.weight_stats
        spec = graph.spec
        components = {c.name: c for c in stats.components}
        for layer, weights, repeats in spec._iter_weights():
            if not isinstance(layer, MixtureOfExpertsLayer):
                continue
            load = ExpertLoad.uniform(layer.num_experts, layer.num_experts_per_tok,
                                      layer.shared_experts if layer.fused else 0,
                                      pool_tokens, par.ep_size, resident_experts=weights[0].dims[0])
            # 通用 MoE 的专家和稠密权重同属 layers，不能直接缩放整个组件。
            for w in weights:
                if w.buffer:
                    continue
                c = components[w.kind]
                unit = c.bytes_with_quant(quant, local=True) / c.card_params
                total -= (1 - load.weight_read_ratio) * w.flat_params * repeats * unit
        return total

    @abstractmethod
    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        """KV cache bytes per token per sequence (all layers)."""
    
    @abstractmethod    
    def generic_model_spec(self, meta: ModelMeta, framework_config: "FrameworkConfig", expand: bool) -> ModelSpec:
        """"generic model spec"""

def create_archprofile_obj(meta: "ModelMeta", framework_config: "FrameworkConfig", expand: bool = False):
    """由 meta.model_profile_cls 构造 ArchProfile（spec 权威入口）。"""
    if meta.model_profile_cls is not None:
        return meta.model_profile_cls(meta, framework_config, expand)
    else:
        raise RuntimeError(f"error current meta.model_profile_cls is None !")


class BaseArchProfile(ArchProfile):
    """通用参数化评估 profile（R28）：不做模型结构搭建（spec/graph 恒为 None）。

    仅凭 config.json 超参解析估算：参数量/激活/权重显存（含块量化 scale）、
    标准 GQA KV、FLOPs（matmul=2×激活参数、attention=4·q·kv·nh·hd）。
    适用于尚无专用 profile 的新模型（如 qwen3.8/qwen4/kimi 系列）的快速评估。
    """
    family = "base"

    def __init__(self, meta: ModelMeta, framework_conf: "FrameworkConfig", expand: bool = False):
        self.meta = meta
        self.framework_conf = framework_conf
        self.validate_parallel(meta, framework_conf.parallel)
        self.spec = None
        self.graph = None
        self.phase_models = {
            PREFILL: PhaseModel(PREFILL, None),
            DECODE: PhaseModel(DECODE, None),
        }
        self._weight_stats = self._analytic_weight_stats()

    @property
    def weight_stats(self) -> "WeightStats":
        return self._weight_stats

    def generic_model_spec(self, meta: ModelMeta, framework_config: "FrameworkConfig", expand: bool) -> ModelSpec:
        return None                       # R28：无结构搭建

    def kv_bytes_per_token(self, meta, dt: str, tp: int, pp: int = 1) -> float:
        nkv = max(meta.num_key_value_heads // max(tp, 1), 1)
        return 2.0 * meta.num_hidden_layers * nkv * meta.head_dim * DTYPE_BYTES.get(dt, 2.0) / max(pp, 1)

    # ------------------------------------------------------------------
    # 解析式参数量（与 graph 侧 generic dense/moe 契约同源）
    # ------------------------------------------------------------------
    def _per_layer_attn_params(self, meta) -> int:
        h = meta.hidden_size
        nh, nkv, hd = meta.num_attention_heads, meta.num_key_value_heads, meta.head_dim
        return h * (nh + 2 * nkv) * hd + nh * hd * h + 2 * h      # qkv + o + 2 norm

    def _analytic_weight_stats(self) -> "WeightStats":
        """解析式权重统计：不经过 spec/graph，直接按 config 超参套公式。

        组件口径与 graph 侧 generic dense/moe builder 一致（embed/layers/
        routed_experts/mtp/lm_head），保证 base profile 与专用 profile 的
        [weights] 报告可比。MoE 专家只计 (topk+S) 个激活专家为 active。
        """
        from ..metadata.dtypes import resolve_component_dtype
        from ..statistics.weights import WeightComponent, WeightStats

        meta, q = self.meta, self.meta.quant
        h, vocab = meta.hidden_size, meta.vocab_size
        L = meta.num_hidden_layers
        # MoE 模型前 first_k_dense_replace 层为 dense FFN，其余走 MoE 公式
        n_dense = (min(meta.first_k_dense_replace or 0, L) if meta.is_moe else L)
        n_moe = L - n_dense
        mi = meta.moe_intermediate_size or meta.intermediate_size
        E = meta.num_experts or 0
        S = meta.num_shared_experts or 0
        topk = meta.num_experts_per_tok or 1

        def _comp(name, params, kind, active=None):
            # dtype 决策序：embed/lm_head 等按组件映射，层内权重跟随量化方法
            dt = resolve_component_dtype(meta, kind,
                                         q.method if kind in ("layers", "routed_experts", "mtp")
                                         else "bf16")
            w = WeightComponent(
                name=name, params=params, dtype=dt,
                bytes=q.bytes_for(params, dt),
                # scale 开销 = 量化总字节 − 理想 dtype 字节（块量化额外 scale）
                scale_bytes=max(q.bytes_for(params, dt) - params * DTYPE_BYTES.get(dt, 2.0), 0.0),
                active_params=params if active is None else active,
                fixed_dtype=(dt == "bf16" and q.method != "bf16"))
            return w

        comps = [_comp("embed", vocab * h, "embed")]
        attn_total = self._per_layer_attn_params(meta) * L
        comps.append(_comp("layers", attn_total, "layers"))
        # FFN：dense 模型全层 dense mlp；MoE 模型 dense 前缀 n_dense + MoE 层
        comps.append(_comp("layers", 3 * h * meta.intermediate_size * n_dense, "layers"))
        if n_moe and E:
            comps.append(_comp("layers", h * E * n_moe, "layers"))          # router
            comps.append(_comp("routed_experts", (E + S) * 3 * h * mi * n_moe,
                               "routed_experts",
                               active=(topk + S) * 3 * h * mi * n_moe))
        if meta.num_nextn_predict_layers:
            mtp_each = self._per_layer_attn_params(meta) + 3 * h * meta.intermediate_size + 2 * h
            # MTP 块只在 draft 阶段跑，decode 主路径不计激活参数
            comps.append(_comp("mtp", mtp_each * meta.num_nextn_predict_layers, "mtp",
                               active=0))
        comps.append(_comp("lm_head", vocab * h, "lm_head"))
        return WeightStats.build(comps, mtp_names=("mtp",), embed_params=vocab * h)

    def _projection_params(self, width):
        """全层 QKV + O 矩阵参数；KV 头不足时复制，两个 Norm 不属于投影。"""
        m = self.meta
        q = m.num_attention_heads // width
        kv = max(1, m.num_key_value_heads // width)
        return 2 * m.num_hidden_layers * m.hidden_size * m.head_dim * (q + kv)

    def local_weight_bytes(self, quant, par):
        """解析模型的单卡权重（未分 PP），显存容量与 Decode 权重读取共用。"""
        ws = self._weight_stats
        # vLLM PCP 下 EP 可以覆盖多个 TP 组；仅专家部分改用 EP 分母。
        experts_div = par.ep_size if par.ep_enabled else par.tp_size
        total = sum(c.bytes_with_quant(quant) / (experts_div if c.name == 'routed_experts' else par.tp_size)
                    for c in ws.components)
        if par.attention_tp_size != par.tp_size or par.attention_tp_size > self.meta.num_key_value_heads:
            # 仅替换原本平均分给 TP 的投影份额，保留词表和 FFN 口径。
            layer = next(c for c in ws.components if c.name == 'layers')
            local = self._projection_params(par.attention_tp_size)
            extra = local - self._projection_params(1) / par.tp_size
            total += extra * layer.bytes_with_quant(quant) / layer.params
        return total

    def active_weight_bytes(self, quant, par, pool_tokens: int) -> float:
        """解析模型的专家总量按比例均摊，无整数槽位补齐，先算全池去重比例。"""
        total = self.local_weight_bytes(quant, par)
        meta = self.meta
        if not meta.is_moe:
            return total
        load = ExpertLoad.uniform(meta.num_experts, meta.num_experts_per_tok or 1,
                                  meta.num_shared_experts, pool_tokens)
        divisor = par.ep_size if par.ep_enabled else par.tp_size
        experts = sum(c.bytes_with_quant(quant) for c in self.weight_stats.components
                      if c.name == 'routed_experts')
        return total - experts / divisor * (1 - load.weight_read_ratio)

    def flop_components(self, tokens, kv_len=None, tp=None, ep=None, pool_requests_per_local=None,
                        *, visible_kv=None):
        """单请求单卡的线性层与 Attention 工作量，分块时另给累计可见 KV。"""
        par = self.framework_conf.parallel
        if tp is not None and tp != par.tp_size:
            par = replace(par, tp_size=max(int(tp), 1))
        tp, ep = par.tp_size, par.ep_size if ep is None else max(int(ep), 1)
        meta = self.meta
        ws = self._weight_stats
        experts_active = sum(c.active_params for c in ws.components
                             if c.name == "routed_experts")
        dense_active = ws.active_excl_embed - experts_active
        lm = next((c.params for c in ws.components if c.name == "lm_head"), 0)
        # matmul FLOPs = 2×参数量；dense/lm_head 按 TP 切分，专家按 EP 摊
        # （无 EP 时随 MoE 层内 TP 切分）；均按激活专家数（topk+S），不按全量
        matmul_per_token = 2.0 * (dense_active + lm) / tp
        s = max(int(tokens), 1)
        prefill = kv_len is None
        heads = par.attention_heads_for(meta.num_attention_heads, prefill=prefill)
        q_pos = par.local_query_length(s) if prefill else 1
        kv = (visible_kv or s) if prefill else par.kv_rows(kv_len)
        attn = meta.num_hidden_layers * 4.0 * q_pos * kv * heads * meta.head_dim
        rows = s if prefill and par.framework == 'sglang' else q_pos
        linear = matmul_per_token * rows
        # 解析模型没有 Dispatch 张量；按同样的池内有效请求数估算专家负载。
        if ep > 1:
            pool = par.ep_dp_size if pool_requests_per_local is None else pool_requests_per_local
            expert_rows = q_pos * (par.pcp_size if prefill else 1) * pool / ep
        else:
            expert_rows = rows / tp
        linear += 2.0 * experts_active * expert_rows
        if par.attention_tp_size != tp or par.attention_tp_size > meta.num_key_value_heads:
            linear -= 2.0 * self._projection_params(1) / tp * rows
            linear += 2.0 * self._projection_params(par.attention_tp_size) * q_pos
        return linear, attn
