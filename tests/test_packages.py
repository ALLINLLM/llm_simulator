"""检查公开入口属于实际提供实现的子包。"""
from pathlib import Path

import pytest


def test_metadata_exports():
    from llmsim.model.metadata import QuantSpec, DTYPE_BYTES
    assert DTYPE_BYTES['fp8'] == 1.0 and QuantSpec().method == 'bf16'


def test_config_exports():
    from llmsim.config import FrameworkConfig
    from llmsim.model.structure import ParallelConfig
    assert FrameworkConfig().quant == 'bf16'
    assert FrameworkConfig().parallel == ParallelConfig()


@pytest.mark.parametrize('subsystem', ['metadata', 'structure', 'execution', 'statistics', 'layers', 'operators'])
def test_packages_are_regular_packages(subsystem):
    from importlib import import_module
    pkg = import_module(f'llmsim.model.{subsystem}')
    assert Path(pkg.__file__).name == '__init__.py'
