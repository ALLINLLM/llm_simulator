"""框架、调度与容量估算策略；设备性能参数由 backends 单独装载。"""
from ..util import load_resource_yaml, load_yaml


def load_calibration(yaml_path=None) -> dict:
    """用场景文件覆盖指定项，保留同组未改动的默认值。"""
    defaults = load_resource_yaml(__package__, 'calibration.yaml')
    if not yaml_path:
        return defaults
    overrides = load_yaml(yaml_path)
    if not isinstance(overrides, dict):
        raise ValueError('场景校准文件必须是映射')
    for key, value in overrides.items():
        if key not in defaults:
            raise ValueError(f'未知场景校准项: {key}')
        group = defaults[key]
        if isinstance(group, dict):
            if not isinstance(value, dict):
                raise ValueError(f'{key} 必须是映射')
            if key != 'framework_utilization' and value.keys() - group.keys():
                raise ValueError(f'未知 {key} 校准项: {sorted(value.keys() - group.keys())}')
            group.update(value)
        else:
            defaults[key] = value
    return defaults
