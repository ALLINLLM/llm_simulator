"""V4 mHC 多通道残差：Attention 和 MoE 前后混合，以及末端通道折叠。"""
from ..core import NormLayer, WeightSpec, _KernelLayer


def _weights(meta, name, *, head=False):
    channels = meta.hc_mult
    mix = (2 + channels) * channels
    sizes = [('fn', [mix, channels * meta.hidden_size]), ('scale', [mix]), ('base', [3] if head else [mix])]
    return [WeightSpec(f'{name}.{key}', shape, kind='mhc', dtype='float32') for key, shape in sizes]


def _attrs(meta):
    return {'hc_mult': meta.hc_mult, 'hidden_size': meta.hidden_size}


def before_attention(meta, suffix, t, residual):
    return [
        _KernelLayer(f'mhc_pre{suffix}', 'mhc_pre', [residual],
                     [t('x_mhc_post_min'), t('x_mhc_comb_min'), t('x_mhc_input')],
                     weight=_weights(meta, f'pre_mhc_pre{suffix}'), attrs=_attrs(meta)),
        NormLayer(f'mhc_norm_pre{suffix}', [t('x_mhc_input')], [t('x_mhc_input_norm')],
                  hidden=meta.hidden_size, wkind='mla'),
    ]


def between_attention_and_moe(meta, suffix, t, residual):
    return [
        _KernelLayer(f'post_mhc_post{suffix}', 'mhc_post',
                     [t('attn_out'), residual, t('x_mhc_post_min'), t('x_mhc_comb_min')],
                     [t('post_residual_mhc')], attrs=_attrs(meta)),
        _KernelLayer(f'post_mhc_pre{suffix}', 'mhc_pre', [t('post_residual_mhc')],
                     [t('post_x_mhc_post_min'), t('post_x_mhc_comb_min'), t('post_x_mhc_input')],
                     weight=_weights(meta, f'post_mhc_pre{suffix}'), attrs=_attrs(meta)),
        NormLayer(f'mhc_norm_post{suffix}', [t('post_x_mhc_input')], [t('y_hc')],
                  hidden=meta.hidden_size, wkind='mla'),
    ]


def after_moe(meta, suffix, t):
    return _KernelLayer(f'post_mlp_mhc_post{suffix}', 'mhc_post',
                        [t('y_mlp'), t('post_residual_mhc'), t('post_x_mhc_post_min'), t('post_x_mhc_comb_min')],
                        [t('mlp_post_residual_mhc')], attrs=_attrs(meta))


def collapse(meta, tail):
    return _KernelLayer('hc_collapse', 'hc_head', tail, ['hc_head_output'],
                        weight=_weights(meta, 'hc_head_op', head=True),
                        attrs=dict(_attrs(meta), op_type='hc_collapse'))
