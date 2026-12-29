"""模型存储精度、运行时激活量化范围与组件精度覆盖规则。"""

DTYPE_BYTES = {
    'bf16': 2.0, 'fp16': 2.0, 'fp32': 4.0,
    'fp8': 1.0, 'fp8_e4m3': 1.0, 'fp8_e5m2': 1.0,
    'int8': 1.0, 'int4': 0.5, 'fp4': 0.5,
    'int64': 8.0, 'int32': 4.0, 'int16': 2.0,
}

FP8_DTYPES = ('fp8', 'fp8_e4m3', 'fp8_e5m2')
BLOCKED_DTYPES = (*FP8_DTYPES, 'int8', 'int4', 'fp4')
# INT4 可按块存储权重，但不默认插入激活量化节点。
ACTIVATION_QUANT_DTYPES = (*FP8_DTYPES, 'int8', 'fp4')


def _component_key(name: str) -> str:
    """将图中的组件名归到 checkpoint 的 layer_dtypes 键。"""
    if 'expert' in name:
        return 'experts'
    if name == 'mla':
        return 'attention'
    if name in ('dense_ffn', 'layers'):
        return 'mlp'
    return name


def resolve_component_dtype(meta, name: str, quant_default: str) -> str:
    """显式分组优先；专家组其次看 expert_dtype，再用构造器的缺省精度。"""
    key = _component_key(name)
    quant = meta.quant
    fallback = quant.expert_dtype if key == 'experts' else None
    return quant.dtype_for(key) or fallback or quant_default


def dtype_explicit(meta, name: str) -> bool:
    """显式声明的组件精度不随场景的全局量化选项变化。"""
    key = _component_key(name)
    return key in meta.quant.layer_dtypes or (key == 'experts' and bool(meta.quant.expert_dtype))
