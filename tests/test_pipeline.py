"""流水线关键路径、独立负载与输出口径。"""
from pathlib import Path

import pytest
import yaml

from llmsim.config import PhaseInput, sim_config_from_dict
from llmsim.profile import build_profile, hotspots
from llmsim.sim.workload import schedule
from llmsim.profile.report import _details, _summary
from llmsim.sim.pipeline import StageTime, critical_path
from llmsim.worker.worker import SIMWorker


def test_pipeline_fill_drain_and_blocking_links():
    assert critical_path([[StageTime(2, 0, 0)] * 4] * 5) == (16, 0, 0)
    # 首块 2 + 1 + 3；之后两端最多重叠 2，跨段传输占用两端。
    row = [StageTime(2, 0, 0, 1), StageTime(0, 3, 0)]
    assert critical_path([row] * 3) == (2, 9, 3)
    assert sum(critical_path([row, [StageTime(8, 0, 0, 1), StageTime(0, 1, 0)]])) == 13
    assert critical_path([[StageTime(5, 2, 1)]]) == (5, 2, 1)


def test_pp_chunk_stages_and_phase_overrides(tmp_path):
    cfg = yaml.safe_load(Path('examples/analyze_qwen.yaml').read_text())
    cfg['framework']['parallel']['pp_size'] = 8  # 28 层分为 4×4 和 4×3
    cfg['framework']['chunked_prefill']['chunk_size_tokens'] = 1024
    cfg['infer'].update(prefill={'input_tokens': 4097, 'num_requests': 8},
                        decode={'input_tokens': 2048, 'num_requests': 12})
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    w = SIMWorker(path, None, None, False)
    pre, dec = build_profile(w)
    assert [(s.width, s.kv) for s in schedule(w.sc.framework, w.sc.infer, w.sc.calibration)[:-1]] == [
        (1024, 1024), (1024, 2048), (1024, 3072), (1024, 4096), (1, 4097)]
    assert pre.rows[0].step.batch == 8
    assert (dec.rows[0].step.batch, dec.rows[0].step.kv) == (12, 2176)
    assert len(pre.pp_stages) == 8
    assert sum(r.calls for r in pre.rows if r.kernel == 'attention') == 28 * 5
    assert sum(r.calls for r in pre.rows if r.kernel == 'send') == 7 * 5
    assert max(s.total_ms for s in pre.pp_stages.values()) <= pre.e2e_ms < pre.device_ms
    assert sum(r['阶段占比 %'] for r in hotspots([pre])) == pytest.approx(1)
    assert {(r['总请求数'], r['输入长度']) for r in _details(w, [pre, dec])} == {(8, 4097), (12, 2048)}
    analysis = w.run_analysis()
    assert analysis.compute.ttft_s * 1000 == pytest.approx(pre.e2e_ms)
    assert analysis.compute.tpot_ms == pytest.approx(dec.e2e_ms)
    assert analysis.compute.throughput_tps == pytest.approx(12000 / dec.e2e_ms)
    _, summary = next(row for row in _summary(w, [pre, dec], analysis) if row[1][0] == 'TTFT')
    assert summary[2] == pytest.approx(sum(summary[3:7]))
    assert summary[8] - summary[9] == pytest.approx(summary[2])
    w.sc.framework.chunked_prefill.pp_overlap = False
    serial, dec2 = build_profile(w)
    assert serial.e2e_ms == pytest.approx(pre.device_ms)
    assert dec2.e2e_ms == dec.e2e_ms
    w.sc.infer.prefill = PhaseInput(128, 1)
    w.sc.framework.chunked_prefill.pp_overlap = True
    single, dec3 = build_profile(w)
    assert single.overlap_ms == 0 and dec3.e2e_ms == dec.e2e_ms


def test_prefill_chunks_ignore_dcp_and_average_prior_chunks():
    from llmsim.config import ChunkedPrefillConfig, FrameworkConfig
    from llmsim.sim.workload import prefill_chunks

    common = dict(chunked_prefill=ChunkedPrefillConfig(enabled=True, chunk_size_tokens=1024))
    plain = FrameworkConfig(**common)
    dcp = FrameworkConfig(tp_size=4, dcp_size=4, **common)

    expected = [(1024, 2048, 4)]
    assert list(prefill_chunks(plain, 4096)) == expected
    assert list(prefill_chunks(dcp, 4096)) == expected
    assert list(prefill_chunks(plain, 4097)) == [(1024, 2048, 4), (1, 4097, 1)]
    assert list(prefill_chunks(plain, 4096, cached=512)) == [(1024, 2560, 4)]


def test_phase_defaults_and_validation():
    sc = sim_config_from_dict({'infer': {'input_tokens': 77, 'decode': {'num_requests': 2}}})
    assert sc.infer.resolve(sc.framework, prefill=True) == (77, 100)
    assert sc.infer.resolve(sc.framework, prefill=False) == (77, 2)
    with pytest.raises(ValueError):
        PhaseInput(num_requests=0)
    with pytest.raises(ValueError):
        sim_config_from_dict({'framework': {'chunked_prefill': {'pp_overlap': 'false'}}})
