from __future__ import annotations

import math
from dataclasses import dataclass, field

DTYPE_BYTES = {
    "bf16": 2.0, "fp16": 2.0, "fp32": 4.0,
    "fp8": 1.0, "fp8_e4m3": 1.0, "fp8_e5m2": 1.0,
    "int8": 1.0, "int4": 0.5, "fp4": 0.5,
    "int64": 8.0, "int32": 4.0, "int16": 2.0,  
    
}

_BLOCKED_DTYPES = ("fp8", "fp8_e4m3", "fp8_e5m2", "int8", "int4", "fp4")


@dataclass
class QuantSpec:
    method: str = "bf16"
    fmt: str = ""
    block: tuple[int, int] | None = None
    scale_bytes: float = 4.0
    expert_dtype: str | None = None
    excluded: tuple[str, ...] = ()
    exp_type: str = ""
    layer_dtypes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: dict) -> "QuantSpec":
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
        if self.method == "fp8" and self.exp_type in ("fp8_e4m3", "fp8_e5m2", "e4m3", "e5m2"):
            return f"fp8_{self.exp_type}"
        return self.method

    def bytes_for(self, params: int, dtype: str) -> float:
        if dtype == "fp4":
            base = params * 0.5
            return base + math.ceil(params / 32) * 1.0
        base = params * DTYPE_BYTES.get(dtype, 2.0)
        if self.block and dtype in _BLOCKED_DTYPES:
            base += math.ceil(params / (self.block[0] * self.block[1])) * self.scale_bytes
        return base
