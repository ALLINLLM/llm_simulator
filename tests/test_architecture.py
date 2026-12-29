"""独立进程验证依赖方向，避免 pytest 的模块缓存掩盖导入顺序问题。"""
import ast
from graphlib import TopologicalSorter
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path
import subprocess
import sys

import pytest

from llmsim.model.metadata import extract_model_meta


@pytest.mark.parametrize('family', ['v32', 'v4', 'v41'])
@pytest.mark.parametrize('as_list', [True, False])
def test_architecture_only_uses_registered_family(family, as_list):
    name = f'Deepseek{family.upper()}ForCausalLM'
    meta = extract_model_meta(dict(architectures=[name] if as_list else name, num_hidden_layers=4,
                                   hidden_size=64, num_attention_heads=4, vocab_size=128))
    assert meta.arch_family == meta.model_profile_cls.family == f'deepseek_{family}'
    if family == 'v41':
        assert meta.sliding_window == 256


def test_explicit_model_type_precedes_architecture_and_generic_fallback():
    from llmsim.model.models import get_profile
    cfg = {'architectures': ['DeepseekV32ForCausalLM']}
    assert get_profile(dict(cfg, model_type='deepseek_v3')).family == 'deepseek_v3'
    assert get_profile(dict(cfg, model_type='unregistered')).family == 'deepseek_v32'


def isolated(source):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-I', '-c', 'import sys\nsys.path.insert(0, sys.argv[1])\n' + source,
                    str(root / 'src')], check=True, cwd=root)


def test_analysis_and_search_do_not_require_report_modules():
    isolated('''
from llmsim.worker.worker import SIMWorker
from llmsim.deploy.search import search_deployments
worker = SIMWorker('examples/search.yaml', None, None, False)
assert worker.run_analysis().compute.ttft_s > 0
assert search_deployments(worker)['status'] == 'ok'
assert not any(name.startswith('llmsim.profile') or name == 'llmsim.report' for name in sys.modules)
''')


def test_cli_import_leaves_host_logging_and_fault_handlers_alone():
    isolated('''
import logging, faulthandler
logger = logging.getLogger('llmsim.worker.worker')
before = (logger.level, list(logger.handlers), logger.propagate, faulthandler.is_enabled())
import llmsim.cli.main
assert before == (logger.level, logger.handlers, logger.propagate, faulthandler.is_enabled())
''')


def test_model_import_does_not_eagerly_load_subsystems():
    isolated("""
import llmsim.model
assert not any(name.startswith('llmsim.model.') for name in sys.modules)
""")


def test_project_import_directions():
    """检查包内显式导入（包括函数内导入），仅排除纯类型注解。"""
    root = Path(__file__).resolve().parents[1] / 'src'
    modules = {'.'.join(p.relative_to(root).with_suffix('').parts).removesuffix('.__init__'): p
               for p in (root / 'llmsim').rglob('*.py')}
    dependencies = TopologicalSorter()
    for module, path in modules.items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        tree = ast.parse(path.read_text())
        if path.name != '__init__.py':
            # 普通文件不能只包含文档字符串、转发导入和 __all__。
            body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))
                    and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
                    and not (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == '__all__')]
            assert body, f'{module} 没有独立实现，请直接从所属包导入'
        ignored = {child for n in ast.walk(tree)
                   if (isinstance(n, ast.If) and ast.unparse(n.test) == 'TYPE_CHECKING')
                   for child in ast.walk(n)}
        for node in ast.walk(tree):
            if node in ignored:
                continue
            if isinstance(node, ast.ImportFrom):
                base = resolve_name('.' * node.level + (node.module or ''), package)
                targets = [f'{base}.{a.name}' if f'{base}.{a.name}' in modules else base for a in node.names]
            elif isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            else:
                continue
            for target in targets:
                if target.startswith('llmsim.'):
                    assert target in modules, f'{module} 引用了不存在的模块 {target}'
                if target not in modules or target == module:
                    continue
                dependencies.add(module, target)
                if module.startswith('llmsim.backends'):
                    assert target.startswith(('llmsim.backends', 'llmsim.util')), (module, target)
                if module.startswith('llmsim.model.'):
                    assert not target.startswith('llmsim.comm'), (module, target)
                if module.startswith(('llmsim.sim.', 'llmsim.deploy.', 'llmsim.worker.')):
                    assert not target.startswith(('llmsim.profile', 'llmsim.report')), (module, target)
                if module.startswith('llmsim.model.layers'):
                    assert not target.startswith(('llmsim.model.models', 'llmsim.model.execution',
                                                  'llmsim.model.structure.spec', 'llmsim.model.statistics')), (module, target)
                if module.startswith('llmsim.model.operators'):
                    assert not target.startswith(('llmsim.model.layers', 'llmsim.model.models',
                                                  'llmsim.model.structure', 'llmsim.model.statistics',
                                                  'llmsim.model.execution')), (module, target)
    dependencies.prepare()  # 存在循环时会抛出含具体模块路径的 CycleError。


@pytest.mark.parametrize('module', [
    'comm', 'config.gpu', 'graph.ir', 'graph.infershape', 'util.io', 'profile.cost',
    'model.layers.base_layer', 'model.layers.deepseek_layers',
    'model.attributes', 'model.resolver', 'model.ir', 'model.modelspec', 'model.registry',
    'model.parallel', 'model.execution_context', 'model.stats', 'model.layers.context',
    'model.layers.sequence', 'model.layers.pipeline',
])
def test_retired_modules_are_not_importable(module):
    with pytest.raises(ModuleNotFoundError) as error:
        import_module(f'llmsim.{module}')
    assert error.value.name == f'llmsim.{module}'


def test_single_owner_for_graph_and_model_statistics():
    from llmsim import graph
    from llmsim.model import execution, layers, metadata, statistics, structure
    assert metadata.ModelMeta is metadata.attributes.ModelMeta
    assert execution.ExecutionContext is execution.context.ExecutionContext
    assert statistics.WeightStats is statistics.weights.WeightStats
    assert statistics.operator_stats is statistics.graph.operator_stats
    assert structure.ModelSpec is structure.spec.ModelSpec
    assert not hasattr(layers, 'ModelSpec') and not hasattr(execution, 'operator_stats')
    assert not hasattr(graph, 'Graph') and not hasattr(graph, 'TensorSpec')


def test_layer_modules_share_types_and_registered_builders():
    from llmsim.model import layers
    from llmsim.model.layers import attention, decoder, embedding, linear, moe
    from llmsim.model.layers.deepseek import mla, v4
    from llmsim.model.structure.registry import _layer_registry

    for cls in (attention.AttentionLayer, attention.RopeLayer, embedding.VocabEmbeddingLayer,
                embedding.ParallelLmLayer, linear.BaseLinearLayer, linear.QKVColumnParallelLinearLayer,
                moe.MixtureOfExpertsLayer):
        assert cls is getattr(layers, cls.__name__)
    for key, builder in [('dense', decoder.dense_decoder), ('moe', decoder.moe_decoder),
                         ('mla_dense', mla.dense_decoder), ('mla_moe', mla.moe_decoder),
                         ('v4_moe', v4.v4_decoder)]:
        assert _layer_registry.builder(key) is builder


def test_generic_decoder_prefix_is_independent_of_ffn():
    from llmsim.model.layers.decoder import dense_decoder, moe_decoder
    from llmsim.model.structure import ParallelConfig

    meta = extract_model_meta(dict(model_type='llama', hidden_size=128, num_hidden_layers=2,
                                   num_attention_heads=8, vocab_size=256, num_local_experts=4,
                                   num_experts_per_tok=2, intermediate_size=512))
    for index, expanded in [(0, False), (0, True), (1, True)]:
        dense, moe = (build(meta, ParallelConfig(tp_size=2), index, expanded)
                      for build in (dense_decoder, moe_decoder))
        assert dense.stream_outputs == moe.stream_outputs
        assert dense.sub_layers[:-3] == moe.sub_layers[:-2]
        assert dense.sub_layers[-3].kernel == 'gateup_proj'
        assert moe.sub_layers[-1].kernel == 'moe_experts'


def test_hardware_has_one_owner():
    from llmsim import backends, config, sim, util
    sc = config.SimConfig()
    assert isinstance(sc.hardware, backends.HardwareConfig)
    assert not any(hasattr(sc, key) for key in ('cpu', 'backend_name', 'gpu_yaml'))
    assert not hasattr(config, 'HardwareConfig') and not hasattr(config.config, 'HardwareConfig')
    assert not hasattr(sim, 'load_calibration') and not hasattr(util, 'pkg_config_path')
    assert not {'profile', 'utilization', 'dtype_bytes'} & sc.calibration.keys()
