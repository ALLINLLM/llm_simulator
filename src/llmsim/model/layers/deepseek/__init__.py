"""DeepSeek 家族的子层构造器。导入时注册 MLA 和 V4 Decoder 模板。"""
from .endpoints import embedding_layers, mtp_layer, output_layers
from .mla import dense_decoder, moe_decoder
from .v4 import v4_decoder

__all__ = ['embedding_layers', 'mtp_layer', 'output_layers', 'dense_decoder', 'moe_decoder', 'v4_decoder']
