"""量化规格与字节数估算。

QuantSpec 把 checkpoint 的 quantization_config 归一化为统一口径（fp8/int4/int8/
块量化），供权重显存估算（bytes_for）与混合 dtype 决策（dtype_for/effective_dtype）使用。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# 常见 dtype 单参数字节数；未知 dtype 在 bytes_for 中按 2B（bf16）兜底
DTYPE_BYTES = {
    "bf16": 2.0, "fp16": 2.0, "fp32": 4.0,
    "fp8": 1.0, "fp8_e4m3": 1.0, "fp8_e5m2": 1.0,
    "int8": 1.0, "int4": 0.5, "fp4": 0.5,
    "int64": 8.0, "int32": 4.0, "int16": 2.0,  
    
}

# 支持块量化 scale 开销的 dtype；bytes_for 中对这些 dtype 按 block 数补 scale 字节
_BLOCKED_DTYPES = ("fp8", "fp8_e4m3", "fp8_e5m2", "int8", "int4", "fp4")


@dataclass
class QuantSpec:
    """量化规格（归一化后的口径）。

    method 为归一化量化方法（bf16/fp8/int8/int4）；block 为块量化 weight_block_size；
    scale_bytes 为每个 scale 元素字节数（ue8m0→1，否则 fp32 4）；excluded 为
    modules_to_not_convert 列表；layer_dtypes 为逐权重组显式 dtype（决策序最高）。
    """
    method: str = "bf16"
    # checkpoint 原始 fmt/格式字段，原样保留供上层区分子格式
    fmt: str = ""
    # 块量化 (b0, b1)；None 表示非块量化
    block: tuple[int, int] | None = None
    scale_bytes: float = 4.0
    # MoE 专家独立 dtype（config.expert_dtype / quantization_config.expert_dtype）
    expert_dtype: str | None = None
    excluded: tuple[str, ...] = ()
    # fp8 子格式 e4m3/e5m2（来自 fp8_exp_type/fmt/activation_scheme；非 fp8 为空）
    exp_type: str = ""
    layer_dtypes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: dict) -> "QuantSpec":
        """从 HF config.json 归一化量化配置。

        awq/gptq→int4、bitsandbytes/smoothquant→int8、fp8 系→fp8，none/缺失→bf16；
        fp8 无显式 exp_type 时默认 e4m3；scale_fmt=ue8m0 时 scale 按 1 字节计。
        """
        q = config.get("quantization_config") or {}
        method = str(q.get("quant_method") or "none").lower()
        if method in ("awq", "gptq", "autoawq"):
            method = "int4"
        elif method in ("int8", "bitsandbytes", "smoothquant"):
            method = "int8"
        elif method in ("fp8", "fbgemm_fp8", "mxfp8"):
            method = "fp8"
        elif method in ("none", ""):
            method = "bf16"
        b = q.get("weight_block_size")
        block = None
        if b and len(b) == 2:
            try:
                b0, b1 = int(b[0]), int(b[1])
                if b0 > 0 and b1 > 0:
                    block = (b0, b1)
            except (TypeError, ValueError):
                block = None
        scale_bytes = 1.0 if str(q.get("scale_fmt") or "").lower() == "ue8m0" else 4.0
        excluded = tuple(q.get("modules_to_not_convert") or q.get("ignored_layers") or ())
        expert = (config.get("expert_dtype") or q.get("expert_dtype") or "")
        expert_dtype = str(expert).lower() or None
        exp_type = str(q.get("fp8_exp_type") or q.get("fmt") or q.get("activation_scheme") or "").lower()
        if method == "fp8":
            if exp_type not in ("e4m3", "e5m2"):
                exp_type = "e4m3"
        else:
            exp_type = ""
        ld = q.get("layer_dtypes") or config.get("layer_dtypes") or {}
        layer_dtypes = {str(k).lower(): str(v).lower() for k, v in ld.items()}
        return cls(method=method, fmt=str(q.get("fmt") or "").lower(), block=block,
                   scale_bytes=scale_bytes, expert_dtype=expert_dtype, excluded=excluded,
                   exp_type=exp_type, layer_dtypes=layer_dtypes)

    def dtype_for(self, kind: str) -> str:
        """4.1 决策顺序 #1：config layer_dtypes"""
        return self.layer_dtypes.get(kind, "")

    def effective_dtype(self) -> str:
        """fp8 按 exp_type 细分为 fp8_e4m3/fp8_e5m2（影响字节数精度口径），其余直接返回 method。"""
        if self.method == "fp8" and self.exp_type in ("fp8_e4m3", "fp8_e5m2", "e4m3", "e5m2"):
            return f"fp8_{self.exp_type}"
        return self.method

    def bytes_for(self, params: int, dtype: str) -> float:
        """估算 params 个参数在 dtype 下的字节数（含 scale 开销）。

        fp4 特殊：0.5B/参数 + 每 32 参数 1B scale；其余块量化 dtype 按
        ceil(params/(b0*b1)) 个 scale 元素补 scale_bytes。
        """
        if dtype == "fp4":
            base = params * 0.5
            return base + math.ceil(params / 32) * 1.0
        base = params * DTYPE_BYTES.get(dtype, 2.0)
        if self.block and dtype in _BLOCKED_DTYPES:
            base += math.ceil(params / (self.block[0] * self.block[1])) * self.scale_bytes
        return base
