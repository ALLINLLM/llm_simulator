"""ArchProfile 抽象基类与解析式评估 profile。

ArchProfile 定义架构建模的统一契约：generic_model_spec 装配计算图 spec、
kv_bytes_per_token 给出每 token KV 显存、weight_stats 统一权重统计。
BaseArchProfile 是不做结构搭建的解析式兜底，仅凭 config.json 超参按公式
估算参数量/激活/权重显存/FLOPs，用于尚无专用 profile 的新模型。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..stats import WeightStats
from ..metadata import DTYPE_BYTES, ModelMeta
from ..modelspec import ModelSpec
from ...config.config import ParallelConfig
from ...graph import Graph
from ..layers.base_layer import WeightSpec


class ArchProfile(ABC):
    """架构 profile 基类：一个 family = 一套 spec 装配 + KV/权重/FLOPs 公式。

    子类职责：generic_model_spec 把 meta 超参装配成 ModelSpec（计算图 IR 的
    模型侧来源），kv_bytes_per_token 实现该架构的 KV cache 公式（普通 MHA/GQA
    与 DeepSeek MLA 系差异极大，故为抽象方法）。
    """

    family: str = "generic"
    spec: ModelSpec | None = None

    def __init__(self, meta:ModelMeta, framework_conf: "FrameworkConfig", expand: bool = False):
        self.meta = meta
        self.framework_conf = framework_conf
        self.spec = self.generic_model_spec(meta, self.framework_conf, expand)
        self.graph = Graph(meta=meta, spec=self.spec,
                            tp_size=framework_conf.tp_size, expanded=expand, num_layers=meta.num_hidden_layers)
        # R29：PP 阶段边界 send/receive（按 decode_layers 均分 stage）
        if framework_conf.pp_size > 1 and self.spec is not None:
            self._insert_pp_comm(framework_conf.pp_size, expand)

    def _update_layerspec_pp_stage(self, piece: "DecodeLayer", stageId: int=0) -> None:
        update_sub_layers = piece.sub_layers if stageId == 0 else piece.sub_layers
        for idx, layer in enumerate(piece.sub_layers):
            layer.layer_name = f"stage{stageId}_{layer.layer_name}"
    
    def _insert_pp_comm(self, pp_size: int, expand: bool = False) -> None:
        """R29：PP 阶段边界通信——按逻辑层数均分 stage（折叠 spec 按层拆分），
        stage 末层追加 send、下一 stage 首层前置 receive。"""
        import copy

        from ..layers.base_layer import _KernelLayer
        dls = self.spec.decode_layers
        total = sum(dl.num_layers for dl in dls)
        if total < pp_size or pp_size < 1:
            return
        per = -(-total // pp_size)          # 每 stage 逻辑层数（向上取整）
        new_dls: list = []
        stages: list[list] = []
        cur: list = []
        cur_layers = 0
        for dl in dls:
            remaining = dl.num_layers
            while remaining > 0:
                take = min(remaining, per - cur_layers)
                if take == dl.num_layers and not cur:
                    piece = dl
                else:
                    piece = copy.deepcopy(dl)          # 浅拷贝：num_layers 独立
                    # piece.sub_layers = list(dl.sub_layers)   # 断开共享列表（R29 边界算子互不影响）
                    piece.num_layers = take
                self._update_layerspec_pp_stage(piece, stageId=len(stages))
                new_dls.append(piece)
                cur.append(piece)
                cur_layers += take
                remaining -= take
                if cur_layers == per and len(stages) < pp_size - 1:
                    stages.append(cur)
                    cur, cur_layers = [], 0
        if cur:
            stages.append(cur)
        self.spec.decode_layers = new_dls
        for si in range(len(stages) - 1):
            stage_last, stage_first = stages[si][-1], stages[si + 1][0]
            if not stage_last.sub_layers or not stage_first.sub_layers:
                continue
            if expand:
                # 展开图：每层有独立流，接口取下一 stage 首层的输入流
                stream = stage_first.sub_layers[0].activate_inputs
            else:
                # 折叠图：层共享同一组流，接口取上一 stage 末层的输出流
                stream = stage_last.sub_layers[-1].outputs
            stream_tmp = [f"{o}_send_out" for o in stream]
            stage_last.add(_KernelLayer(f"pp_send_stage{si}", "send",
                                        stream, stream_tmp))
            stage_first.sub_layers.insert(0, _KernelLayer(f"pp_receive_stage{si}", "receive",
                                                          stream_tmp, stream))

    @property
    def weight_stats(self) -> "WeightStats | None":
        """统一权重统计入口（R28）：普通 profile 代理 spec.weight_stats。"""
        return self.spec.weight_stats if self.spec is not None else None
        
    @staticmethod
    def extract(config: dict) -> dict:
        """Return extra ModelMeta field values parsed from config."""
        return {}
    
    def count(self) -> WeightStats:
        """Per-component parameter/dtype/byte accounting."""
        return self.spec.weight_stats

    def active(self, include_embed: bool = True) -> int:
        """Parameters active for one token."""
        s = self.count()
        return s.active_incl_embed if include_embed else s.active_excl_embed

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
        self.spec = None
        self.graph = None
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
        from ..metadata import resolve_component_dtype
        from ..stats import WeightComponent, WeightStats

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

    # ------------------------------------------------------------------
    # 解析式 FLOPs（对齐 graph 驱动口径：matmul/attention ÷tp、experts ÷ep）
    # ------------------------------------------------------------------
    def estimate_flops(self, tokens: int, kv_len: int | None = None,
                       tp: int = 1, ep: int = 1, attention_coef: float = 1.0) -> float:
        """单 request 单卡 FLOPs。kv_len 给定 → decode 单 token 口径。"""
        tp, ep = max(int(tp), 1), max(int(ep), 1)
        meta = self.meta
        ws = self._weight_stats
        experts_active = sum(c.active_params for c in ws.components
                             if c.name == "routed_experts")
        dense_active = ws.active_excl_embed - experts_active
        lm = next((c.params for c in ws.components if c.name == "lm_head"), 0)
        # matmul FLOPs = 2×参数量；dense/lm_head 按 TP 切分，专家按 EP 摊
        # （无 EP 时随 MoE 层内 TP 切分）；均按激活专家数（topk+S），不按全量
        experts_div = ep if ep > 1 else tp
        matmul_per_token = 2.0 * (dense_active + lm) / tp + 2.0 * experts_active / experts_div
        s = max(int(tokens), 1)
        kv = int(kv_len) if kv_len else s
        # prefill：q_pos=tokens；decode 单 token：q_pos=1、kv=历史长度；attention 按 head 切分 ÷tp
        q_pos = 1 if kv_len else s
        attn = (meta.num_hidden_layers * 4.0 * q_pos * kv
                * meta.num_attention_heads * meta.head_dim * attention_coef) / tp
        if kv_len:
            return matmul_per_token + attn
        return matmul_per_token * s + attn
