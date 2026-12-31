"""离线校验 profile 算子估算、分阶段归因与真实 XLSX 单元格。"""
import importlib.util
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import yaml

from llmsim.cli.main import main
from llmsim.profile import build_profile, hotspots
from llmsim.model.operators.work import COMM, MATRIX, VECTOR
from llmsim.sim.workload import schedule
from llmsim.worker.worker import SIMWorker

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def read_rows(book, index):
    root = ET.fromstring(book.read(f'xl/worksheets/sheet{index}.xml'))
    rows = {}
    for row in root.iter(NS + 'row'):
        cells = {}
        for cell in row.iter(NS + 'c'):
            col = cell.get('r').rstrip('0123456789')
            cells[col] = (cell.findtext(NS + 'is/' + NS + 't') if cell.get('t') == 'inlineStr'
                          else float(cell.findtext(NS + 'v')))
        rows[int(row.get('r'))] = cells
    return rows


class TestProfile(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def config(self, name='parallel', parallel=None):
        cfg = yaml.safe_load((EXAMPLES / f'analyze_{name}.yaml').read_text())
        cfg['model'] = str(EXAMPLES.parent / cfg['model'])
        if parallel is not None:
            cfg['framework']['parallel'] = parallel
        path = self.root / 'config.yaml'
        path.write_text(yaml.safe_dump(cfg))
        return path

    def worker(self, name='parallel', expand=False, parallel=None):
        return SIMWorker(self.config(name, parallel), None, None, expand)

    def export(self, name='parallel'):
        self.assertEqual(main(['profile', '-c', str(self.config(name)), '-o', str(self.root)]), 0)
        return self.root / 'profile.xlsx'

    def test_shapes_concurrency_and_communication(self):
        w = self.worker()
        graph = w.archprofile_obj.graph
        original_shape = graph.tensor('input_ids').shape[:]
        pre, dec = build_profile(w)
        self.assertEqual(graph.tensor('input_ids').shape, original_shape)
        pre_step, dec_step = pre.rows[0].step, dec.rows[0].step
        self.assertEqual(pre.rows[0].inputs[0], ('input_ids', (pre_step.batch, pre_step.seq), 'int64'))
        self.assertEqual(dec.rows[0].inputs[0], ('input_ids', (dec_step.batch, dec_step.seq), 'int64'))
        attn = next(r for r in dec.rows if r.kernel == 'attention')
        self.assertEqual(attn.step.kv, dec_step.kv)
        self.assertEqual(attn.calls, w.meta.num_hidden_layers)
        self.assertGreater(attn.flops, 0)
        collective = next(r for r in pre.rows if r.kernel in ('allreduce', 'reducescatter'))
        self.assertGreater(collective.wire, 0)
        self.assertFalse(any(r.op_type.startswith(('pcp_', 'dcp_')) for r in dec.rows))
        for p in (pre, dec):
            self.assertEqual({r.path for r in p.rows}, {MATRIX, VECTOR, COMM})
            self.assertAlmostEqual(sum(r.ms for r in p.rows), p.device_ms)
            for r in p.rows:
                for u in r.efficiencies:
                    if u is not None:
                        self.assertTrue(0 < u <= 1)

    def test_cp_mode_follows_phase(self):
        from llmsim.profile.report import _details
        for pcp, dcp in [(1, 1), (4, 1), (1, 4), (4, 4), (4, 16)]:
            with self.subTest(pcp=pcp, dcp=dcp):
                parallel = {
                    'prefill': {'tp_size': 4, 'pcp_size': pcp, 'dcp_size': dcp, 'ep_size': 1},
                    'decode': {'tp_size': 4, 'pcp_size': pcp, 'dcp_size': dcp, 'ep_size': 1},
                }
                w = self.worker('cp', parallel=parallel)
                pre, dec = build_profile(w)
                for phase, size, mode in ((pre, pcp, 'pcp'), (dec, dcp, 'dcp')):
                    self.assertEqual({(r['CP'], r['CP 模式']) for r in _details(w, [phase])},
                                     {(size, mode if size > 1 else 'none')})
                    self.assertEqual(any(r.op_type.startswith(mode + '_') for r in phase.rows), size > 1)
                    self.assertEqual(sum(r.calls for r in phase.rows if r.kernel == 'attention'),
                                     w.meta.num_hidden_layers * phase.rows[0].step.repeats)
                self.assertEqual(pre.rows[0].step.seq, pre.rows[0].step.width // pcp)
                self.assertEqual(dec.rows[0].step.kv, dec.rows[0].step.global_kv // dcp)
                self.assertEqual(w.sc.framework.parallel_for(prefill=True).world_size, 4 * pcp)
                for phase in (pre, dec):
                    names = [r.op_type for r in phase.rows]
                    self.assertEqual(names.count('pcp_hidden_gather'), int(pcp > 1))
                    if pcp > 1:
                        self.assertEqual(names[names.index('index_array') - 1], 'pcp_hidden_gather')
                    gather_q = phase is dec and dcp > pcp
                    self.assertEqual('dcp_q_gather' in names, gather_q)
                    self.assertNotIn('dcp_cache_kv_gather', names)
                    self.assertNotIn('dcp_history_kv_gather', names)
                    i = names.index('sparse_mla')
                    attn = phase.rows[i]
                    heads = 128 if gather_q else 32
                    self.assertEqual(attn.inputs[0][1][-1], heads * 576)
                    self.assertEqual(attn.outputs[0][1][-1], heads * 512)
                    self.assertEqual(attn.inputs[1][1][1], attn.step.kv)
                    if gather_q:
                        gather = phase.rows[names.index('dcp_q_gather')]
                        self.assertLess(names.index('dcp_q_gather'), i)
                        self.assertEqual(gather.outputs[0][1:], attn.inputs[0][1:])
                    partial = dcp > 1 and phase is dec
                    self.assertEqual('dcp_lse_gather' in names, partial)
                    self.assertEqual('dcp_topk_gather' in names, dcp > 1 and phase is dec)
                    if 'dcp_topk_gather' in names:
                        pos = names.index('indexer_topk')
                        topk, pack, gather, restore = phase.rows[pos:pos + 4]
                        self.assertEqual([pack.op_type, gather.op_type, restore.op_type],
                                         ['context_payload', 'dcp_topk_gather', 'context_topk_merge'])
                        self.assertEqual(pack.inputs, topk.outputs)
                        self.assertEqual(gather.inputs, pack.outputs)
                        self.assertEqual(restore.inputs, topk.outputs + gather.outputs)
                        self.assertIn(restore.outputs[1], attn.inputs)
                    if partial:
                        lse, merge = phase.rows[i + 1:i + 3]
                        self.assertEqual(lse.op_type, 'dcp_lse_gather')
                        self.assertEqual(lse.inputs[0][2], 'fp32')
                        self.assertEqual(lse.wire, attn.step.batch * attn.step.seq * 32 * (dcp // pcp)
                                         * 4 * (dcp - 1) * attn.calls)
                        self.assertEqual(merge.op_type, 'dcp_output_scatter' if pcp == 1 else 'dcp_output_merge')
                        self.assertEqual(lse.inputs, attn.outputs[1:])
                        self.assertEqual(merge.inputs, attn.outputs[:1] + lse.outputs)
                        self.assertEqual(merge.kernel, 'reducescatter' if pcp == 1 else 'allreduce')
                        if pcp > 1:
                            self.assertEqual(merge.wire, lse.wire * 512 / dcp)
                    if pcp == dcp == 1:
                        self.assertFalse(any(n.startswith(('pcp_', 'dcp_')) for n in names))

    def test_cp_dependencies_and_sp_locality(self):
        def check_cache(rows, at, expected):
            layout, consumer = rows[at-1:at+1]
            self.assertEqual(layout.op_type, 'context_kv_layout')
            self.assertEqual(layout.outputs[0], consumer.inputs[1])
            preceding = rows[:at-1]
            gathers = [r for r in preceding if r.op_type in expected]
            self.assertEqual([r.op_type for r in gathers], expected)
            producers = {out: row for row in preceding for out in row.outputs}
            for edge in gathers:
                producer = producers[edge.inputs[0]]
                if edge.op_type.startswith('pcp_'):
                    self.assertNotEqual(producer.op_type, 'context_payload')
                else:
                    self.assertEqual(producer.op_type, 'context_payload')
                self.assertIn(edge.outputs[0], layout.inputs)
            return gathers

        parallel = {
            'prefill': {'tp_size': 4, 'pcp_size': 4, 'dcp_size': 4, 'ep_size': 1, 'enable_sp': True},
            'decode': {'tp_size': 4, 'pcp_size': 4, 'dcp_size': 4, 'ep_size': 1, 'enable_sp': True},
        }
        for expanded in (False, True):
            w = self.worker('cp', expanded, parallel=parallel)
            pre, dec = build_profile(w)
            names = [r.op_type for r in pre.rows]
            i = names.index('mqa_logists')
            check_cache(pre.rows, i, ['pcp_index_k_gather'])
            step = pre.rows[i].step
            self.assertEqual(pre.rows[i].outputs[0][1], (step.batch, step.seq, 2048))
            self.assertEqual(pre.rows[i].inputs[2][1], (step.batch, step.seq, 64))
            self.assertGreater(pre.rows[i].flops, 0)
            j = names.index('sparse_mla')
            kv, = check_cache(pre.rows, j, ['pcp_kv_gather'])
            self.assertEqual(pre.rows[j-1].outputs[0][1:], pre.rows[j].inputs[1][1:])
            self.assertEqual(kv.inputs[0][1:], ((step.batch, step.seq, 576), 'bf16'))
            for p in (pre, dec):
                expected_calls = p.rows[0].step.repeats * w.meta.num_hidden_layers
                for name in {r.op_type for r in p.rows if r.op_type.startswith(('pcp_', 'dcp_'))}:
                    self.assertEqual(sum(r.calls for r in p.rows if r.op_type == name),
                                     p.rows[0].step.repeats if name == 'pcp_hidden_gather' else expected_calls)
            k = names.index('reducescatter')
            rs, norm, ag = pre.rows[k:k+3]
            self.assertEqual(norm.inputs[0][1], rs.outputs[0][1])
            self.assertEqual(ag.outputs[0][1], rs.inputs[0][1])
            self.assertEqual(ag.outputs[0][1], rs.inputs[0][1])
            index = pre.rows[names.index('index_array')]
            self.assertEqual(index.inputs[0][1][-1], 7168)
            self.assertNotIn('pcp_kv_gather', [r.op_type for r in dec.rows])

    def test_cp_chunks_match_analytic_bytes(self):
        from llmsim.model.layers.parallel.context import analytic_collectives
        w = self.worker('cp')
        fw = w.sc.framework
        fw.chunked_prefill.chunk_size_tokens = 512
        w.sc.infer = replace(w.sc.infer,
                             prefill=replace(w.sc.infer.prefill, input_tokens=1025))
        pre, dec = build_profile(w)
        hidden = [r for r in pre.rows if r.op_type == 'pcp_hidden_gather']
        pre_steps = [s for s in schedule(fw, w.sc.infer, w.sc.calibration) if s.phase == pre.phase]
        self.assertEqual(sum(r.calls for r in hidden), sum(s.repeats for s in pre_steps))
        self.assertEqual(hidden[-1].step.width, pre_steps[-1].width)
        self.assertEqual(hidden[-1].step.kv, pre_steps[-1].kv)
        for phase in (pre, dec):
            analytic = sum(op.infer_traffic(inputs, types, op.infer_shapes(inputs), types) * n * step.repeats
                           for step in schedule(w.sc.framework, w.sc.infer, w.sc.calibration) if step.phase == phase.phase
                           for op, inputs, types, n in analytic_collectives(w.meta, fw.parallel, step))
            wire = sum(r.wire for r in phase.rows if r.op_type.startswith(('pcp_', 'dcp_')))
            self.assertEqual(phase.work.cp_wire, wire)
            self.assertAlmostEqual(analytic, wire)

    def test_dcp_uses_logical_heads_only_inside_attention(self):
        w = self.worker('deepseek_v3_ep')  # TP8，128 个 Q 头，MLA 的 Q 宽度为 512 + 64
        fw = w.sc.framework
        _, base = build_profile(w)

        def linear_work(phase):
            return [(r.op_type, r.inputs, r.outputs, r.flops) for r in phase.rows
                    if r.op_type in ('mla_q_b', 'mla_o_proj', 'gateup_proj', 'down_proj')]

        base_attn = next(r for r in base.rows if r.kernel == 'attention')
        for framework in ('vllm', 'sglang'):
            with self.subTest(framework=framework):
                fw.framework, fw.dcp_size = framework, 4
                pre, dec = build_profile(w)
                self.assertEqual(linear_work(dec), linear_work(base))
                self.assertEqual(next(r for r in pre.rows if r.kernel == 'attention').inputs[0][1][-1], 16 * 576)
                gather = next(r for r in dec.rows if r.op_type == 'dcp_q_gather')
                attn = next(r for r in dec.rows if r.kernel == 'attention')
                scatter = next(r for r in dec.rows if r.op_type == 'dcp_output_scatter')
                self.assertEqual(gather.inputs[0][1][-1], 16 * 576)
                self.assertEqual(gather.outputs[0][1], attn.inputs[0][1])
                self.assertEqual(attn.inputs[0][1][-1], 64 * 576)
                self.assertEqual(attn.inputs[1][1][1], base_attn.step.kv // 4)
                self.assertEqual(attn.flops, base_attn.flops)
                self.assertEqual(scatter.inputs[0][1], attn.outputs[0][1])
                self.assertEqual(scatter.outputs[0][1][-1], 16 * 512)

    def test_prefill_dcp_does_not_gather_history(self):
        parallel = {
            'prefill': {'tp_size': 8, 'dcp_size': 4, 'ep_size': 8},
            'decode': {'tp_size': 8, 'dcp_size': 4, 'ep_size': 8},
        }
        w = self.worker('deepseek_v3_ep', parallel=parallel)
        pre, dec = build_profile(w)
        self.assertNotIn('dcp_history_kv_gather', {r.op_type for r in pre.rows})
        self.assertNotIn('dcp_cache_kv_gather', {r.op_type for r in pre.rows})
        self.assertNotIn('dcp_history_kv_gather', {r.op_type for r in dec.rows})
        self.assertTrue(any(r.op_type == 'dcp_q_gather' for r in dec.rows))

    def test_sglang_pcp_shares_tp_without_sharding_ffn_twice(self):
        path = self.config('cp')
        cfg = yaml.safe_load(path.read_text())
        cfg['framework'].update(name='sglang', parallel={'tp_size': 4, 'pcp_size': 2})
        path.write_text(yaml.safe_dump(cfg))
        w = SIMWorker(path, None, None, False)
        pre, dec = build_profile(w)
        self.assertEqual(w.sc.framework.parallel.world_size, 4)
        self.assertEqual(pre.rows[0].step.seq, pre.rows[0].step.width)
        attn_pre = next(r for r in pre.rows if r.kernel == 'attention')
        self.assertEqual(attn_pre.inputs[0][1][1], pre.rows[0].step.seq // 2)
        mqa = next(r for r in pre.rows if r.kernel == 'mqa_logists')
        self.assertEqual(mqa.outputs[0][1], (mqa.step.batch, mqa.step.seq // 2, 2048))
        self.assertGreater(next(r for r in pre.rows if r.op_type == 'pcp_hidden_gather').calls, 0)
        self.assertFalse(any(r.op_type.startswith(('pcp_', 'dcp_')) for r in dec.rows))
        # SGLang PCP2 在 TP4 内划分，Attention TP=HP=2；Decode 不额外收集 Q 或切 KV。
        attn = next(r for r in dec.rows if r.kernel == 'attention')
        self.assertEqual(attn.inputs[0][1][:2], (attn.step.batch, attn.step.seq))
        self.assertEqual(attn.step.kv, dec.rows[0].step.kv)

    def test_sglang_cp_projection_and_ffn_boundaries(self):
        for pcp, ep, ffn_calls in [(2, 1, 61), (4, 4, 3)]:
            with self.subTest(pcp=pcp, ep=ep):
                path = self.config('cp')
                cfg = yaml.safe_load(path.read_text())
                cfg['framework'].update(name='sglang', parallel={
                    'tp_size': 4, 'pcp_size': pcp, 'ep_size': ep, 'pp_size': 2})
                path.write_text(yaml.safe_dump(cfg))
                w = SIMWorker(path, None, None, False)
                pre, dec = build_profile(w)
                local = pre.rows[0].step.width // pcp
                gather = [r for r in pre.rows if r.op_type == 'pcp_ffn_gather']
                call_factor = w.sc.framework.parallel.tp_size
                self.assertEqual(sum(r.calls for r in gather), ffn_calls * call_factor)
                self.assertEqual(sum(r.wire for r in gather),
                                 ffn_calls * call_factor * pre.rows[0].step.batch * local * 7168 * 2 * (pcp - 1))
                self.assertGreater(sum(r.calls for r in pre.rows if r.op_type == 'pcp_hidden_gather'), 0)
                self.assertEqual(next(r for r in pre.rows if r.kernel == 'send').inputs[0][1][1], local)
                self.assertEqual(next(r for r in pre.rows if r.op_type == 'gateup_proj').inputs[0][1][1],
                                 pre.rows[0].step.width)
                for phase, rows in [(pre, local), (dec, 1)]:
                    qb = next(r for r in phase.rows if r.op_type == 'mla_q_b')
                    self.assertEqual(qb.inputs[2][1], (32 * pcp * 192, 1536))
                    self.assertEqual(qb.flops, 2 * qb.step.batch * rows * 1536 * 32 * pcp * 192 * qb.calls)
                    self.assertEqual(qb.inputs[3][2], 'fp32')
                    o = next(r for r in phase.rows if r.op_type == 'mla_o_proj')
                    self.assertEqual(o.inputs[0][1], (o.step.batch, rows, 32 * pcp * 128))
                    reduces = [r for r in phase.rows if r.kernel == 'allreduce' and 'mla_o_proj' in r.name]
                    self.assertEqual(sum(r.calls for r in reduces),
                                     61 * (w.sc.framework.parallel.tp_size if phase is pre else 1)
                                     if pcp == 2 else 0)
                    self.assertFalse(any(r.op_type == 'attention_input_layout' for r in phase.rows))
                self.assertFalse(any(r.op_type.startswith('pcp_') for r in dec.rows))

    def test_sp_replaces_collective_without_sharding_gemm_or_kv(self):
        sp_parallel = {
            'prefill': {'tp_size': 4, 'pp_size': 1, 'dp_size': 2,
                        'enable_sp': True, 'sp_min_tokens': 128},
            'decode': {'tp_size': 4, 'pp_size': 1, 'dp_size': 2,
                       'enable_sp': True, 'sp_min_tokens': 128},
        }
        base_parallel = {
            'prefill': {'tp_size': 4, 'pp_size': 1, 'dp_size': 2,
                        'enable_sp': False, 'sp_min_tokens': 128},
            'decode': {'tp_size': 4, 'pp_size': 1, 'dp_size': 2,
                       'enable_sp': False, 'sp_min_tokens': 128},
        }
        w = self.worker('parallel', parallel=sp_parallel)
        pre, dec = build_profile(w)
        base, base_dec = build_profile(self.worker('parallel', parallel=base_parallel))
        self.assertEqual(dec.device_ms, base_dec.device_ms)  # Decode 未达到 SP 阈值
        self.assertEqual(sum(r.flops for r in pre.rows if r.path == MATRIX),
                         sum(r.flops for r in base.rows if r.path == MATRIX))
        i = next(i for i, r in enumerate(pre.rows) if r.kernel == 'reducescatter')
        rs = pre.rows[i]
        norm = next(r for r in pre.rows[i + 1:] if r.kernel == 'norm')
        ag = next(r for r in pre.rows[i + 1:] if r.kernel == 'allgather')
        residual_ag = next(r for r in pre.rows[i + 1:] if r.kernel == 'allgather' and 'residual' in r.name)
        self.assertGreater(sum(r.wire for r in pre.rows), sum(r.wire for r in base.rows))
        self.assertEqual((norm.kernel, ag.kernel, residual_ag.kernel),
                         ('norm', 'allgather', 'allgather'))
        self.assertEqual([rs.sp_size, norm.sp_size, ag.sp_size, residual_ag.sp_size], [4, 4, 4, 4])
        self.assertTrue(all(r.sp_size == 1 for r in dec.rows))
        self.assertEqual(norm.inputs[0][1], rs.outputs[0][1])
        self.assertEqual(ag.outputs[0][1], rs.inputs[0][1])
        self.assertEqual(residual_ag.outputs[0][1], rs.inputs[0][1])
        self.assertGreater(rs.wire, 0)
        self.assertEqual(ag.wire, residual_ag.wire)
        self.assertGreater(ag.wire, 0)
        self.assertFalse(any(r.kernel == 'reducescatter' for r in base.rows))

    def test_invalid_dcp_rejected_before_graph_build(self):
        path = self.config('parallel')
        cfg = yaml.safe_load(path.read_text())
        cfg['framework']['parallel']['dcp_size'] = 4
        path.write_text(yaml.safe_dump(cfg))
        with self.assertRaisesRegex(ValueError, 'KV'):
            SIMWorker(path, None, None, False)

    def test_expansion_and_pp_boundaries(self):
        for expand in (False, True):
            for phase in build_profile(self.worker('qwen', expand)):
                self.assertEqual(sum(r.calls for r in phase.rows if r.op_type == 'qkv_proj'), 28)
                sends = [r for r in phase.rows if r.kernel == 'send']
                recvs = [r for r in phase.rows if r.kernel == 'receive']
                self.assertEqual([r.pp_stage for r in sends], [0, 1, 2])
                self.assertEqual([r.pp_stage for r in recvs], [1, 2, 3])
                stages = phase.pp_stages
                for tx, rx in zip(sends, recvs, strict=True):
                    self.assertEqual(tx.calls, 1)
                    self.assertEqual(rx.paired_send, tx.name)
                    self.assertEqual(rx.wire, tx.wire)
                    self.assertGreater(rx.wire, 0)
                    self.assertGreater(rx.link_ms, 0)
                    self.assertEqual(rx.ms, tx.ms)
                    self.assertEqual(rx.accounted_ms, 0)
                    self.assertEqual(stages[rx.pp_stage].receive_ms, rx.ms)
                    self.assertEqual(stages[tx.pp_stage].send_ms, tx.ms)
                self.assertAlmostEqual(sum(s.total_ms - s.receive_ms for s in stages.values()), phase.device_ms)
                self.assertAlmostEqual(sum(s.comm_ms - s.receive_ms for s in stages.values()), phase.comm_ms)
                hot = list(hotspots([phase]))
                self.assertAlmostEqual(sum(r['阶段占比 %'] for r in hot), 1)
                self.assertAlmostEqual(sum(r['通信字节'] for r in hot),
                                       sum(r.wire for r in phase.rows if r.kernel != 'receive'))

    def test_unpaired_receive_is_not_free(self):
        from llmsim.model.layers.core import _KernelLayer
        w = self.worker('qwen')
        for phase_model in w.archprofile_obj.phase_models.values():
            spec = phase_model.graph.spec
            spec.embed = [_KernelLayer('rx', 'receive', ['input_ids'], ['payload'], attrs={'pp_stage': 1})]
            spec.decode_layers = []
            spec.lm_head = []
        for phase in build_profile(w):
            rx, = phase.rows
            self.assertIsNone(rx.paired_send)
            self.assertGreater(rx.ms, 0)
            self.assertEqual(phase.comm_ms, rx.ms)
            self.assertEqual(phase.pp_stages[1].receive_ms, rx.ms)

    def test_pp_xlsx_local_and_global_times(self):
        w = self.worker('qwen')
        phases = build_profile(w)
        with ZipFile(self.export('qwen')) as book:
            detail = read_rows(book, 1)
        cols = {name: col for col, name in detail[1].items()}
        for phase in ('Prefill', 'Decode'):
            rows = [r for r in detail.values() if r.get(cols['阶段']) == phase]
            self.assertAlmostEqual(sum(r[cols['阶段占比 %']] for r in rows), 1)
            self.assertAlmostEqual(sum(r[cols['Stage 内占比 %']] for r in rows if r[cols['PP Stage']] == 1), 1)
            rx = next(r for r in rows if r[cols['Kernel']] == 'receive')
            self.assertGreater(rx[cols['算子耗时 ms']], 0)
            self.assertGreater(rx[cols['通信字节']], 0)
            self.assertEqual(rx[cols['去重通信字节']], 0)
            self.assertEqual(rx[cols['去重耗时 ms']], 0)
            summary = next(p for p in phases if p.phase == phase)
            self.assertAlmostEqual(summary.pp_stages[1].receive_ms,
                                   rx[cols['算子耗时 ms']])

    def test_expert_parallel_and_mixed_precision(self):
        w = self.worker('deepseek_v3_ep')
        w.sc.hardware.interconnect_bw_gbps = 123
        pre, dec = build_profile(w)
        for p in (pre, dec):
            for kernel in ('dispatch', 'combine'):
                op = next(r for r in p.rows if r.kernel == kernel)
                self.assertEqual(op.link_bw, 123)
                self.assertGreater(op.wire, 0)
            op = next(r for r in p.rows if r.kernel == 'quant_group_matmul')
            self.assertEqual(op.peak, w.gpu.effective_tflops('fp8'))
            self.assertEqual(op.inputs[1][2], 'fp32')
            self.assertEqual(next(r.peak for r in p.rows if r.kernel == 'attention'), 989)

    def test_fp8_scale_memory_and_excel_precision(self):
        from math import prod
        w = self.worker('cp')  # checkpoint scale_fmt=ue8m0
        for phase in build_profile(w):
            for op in phase.rows:
                if op.kernel not in ('quant_matmul', 'quant_group_matmul'):
                    continue
                self.assertEqual([t[2] for t in op.inputs[:4]], ['fp8', 'fp32', 'fp8', 'fp32'])
                self.assertEqual(op.peak, w.gpu.effective_tflops('fp8'))
                sizes = {'fp8': 1, 'fp32': 4, 'bf16': 2}
                if op.kernel == 'quant_group_matmul':
                    # 专家权重读取由实际 active_experts 统计决定，不能再按旧的全局专家数估算。
                    expected = op.expert_weight_bytes
                    expected += op.calls * sum(prod(shape) * sizes[dt]
                                               for index, (_, shape, dt) in enumerate(op.inputs)
                                               if index not in (2, 3))
                    expected += op.calls * sum(prod(shape) * sizes[dt]
                                               for _, shape, dt in op.outputs)
                else:
                    expected = op.calls * sum(prod(shape) * sizes[dt]
                                              for _, shape, dt in op.inputs + op.outputs)
                self.assertAlmostEqual(op.hbm, round(expected), delta=max(1, op.calls))
        with ZipFile(self.export('cp')) as book:
            rows = read_rows(book, 1)
        col = {name: key for key, name in rows[1].items()}
        gemm = next(r for r in rows.values() if r.get(col['Kernel']) == 'quant_matmul')
        self.assertEqual(gemm[col['输入 dtype']], 'fp8; fp32; fp8; fp32')
        self.assertEqual(gemm[col['输出 dtype']], 'bf16')
        self.assertEqual(gemm[col['计费精度']], 'fp8')

    def test_chunk_tail_and_cpu_bound(self):
        w = self.worker('mixed_dtype')
        w.sc.framework.chunked_prefill.chunk_size_tokens = 512
        w.sc.hardware.cpu.sched_cost_us_per_step = 20000
        w.sc.framework.spec_decode.enabled = True
        steps = schedule(w.sc.framework, w.sc.infer, w.sc.calibration)
        self.assertEqual([(s.seq, s.repeats) for s in steps], [(512, 4), (128, 1), (1, 1)])
        pre, dec = build_profile(w)
        self.assertGreater(dec.cpu_wait_ms, 0)
        self.assertAlmostEqual(dec.e2e_ms, (20 + dec.rows[0].step.batch * .001) / 2.4)
        self.assertEqual(sum(r.calls for r in pre.rows if r.op_type == 'embedding'), 5)

    def test_v41_indexer_and_efficiency_weights(self):
        phases = build_profile(self.worker('deepseek_v41'))
        self.assertTrue(any(r.kernel == 'rope' and len(r.inputs) == 3 and r.hbm > 0
                            for r in phases[0].rows))
        for p in phases:
            ranks = list(hotspots([p]))
            self.assertAlmostEqual(sum(r['阶段占比 %'] for r in ranks), 1)
            times = [r['总耗时 ms'] for r in ranks]
            self.assertEqual(times, sorted(times, reverse=True))
            for summary in ranks:
                key = (summary['算子类型'], summary['Kernel'], summary['执行路径'], summary['计费精度'])
                group = [r for r in p.rows if (r.op_type, r.kernel, r.path, r.dtype) == key]
                if summary['访存效率 %'] is not None:
                    self.assertAlmostEqual(summary['访存效率 %'], sum(r.hbm for r in group) / (summary['总耗时 ms'] * 4800 * 1e6))

    def test_report_rows_are_named_dicts(self):
        from llmsim.profile.report import _details
        w = self.worker()
        phases = build_profile(w)
        detail = list(_details(w, phases))
        self.assertIsInstance(detail[0], dict)
        self.assertEqual(detail[0]['输入 dtype'].split('; ')[0], 'int64')
        pre_parallel = w.sc.framework.parallel_for(prefill=True)
        self.assertEqual(detail[0]['TP'], pre_parallel.tp_size)
        self.assertTrue(all(row['SP'] == w.sc.framework.parallel_for(prefill=row['阶段'] == 'Prefill').sp_size
                            for row in detail))
        for row in hotspots(phases):
            self.assertIsInstance(row, dict)
            source = detail[row['明细行号'] - 2]
            self.assertEqual(source['算子名'], row['最慢实例'])
            self.assertEqual(source['阶段'], row['阶段'])

    def test_xlsx_maps_cells_by_name_not_dict_order(self):
        from llmsim.profile.xlsx import write_workbook
        path = self.root / 'order.xlsx'
        rows = [{'阶段': 'Prefill', '排名': 1}, {'排名': 2, '阶段': 'Decode'}]
        write_workbook(path, [('热点分析', rows, [])])
        with ZipFile(path) as book:
            sheet = read_rows(book, 1)
        self.assertEqual(sheet[1], {'A': '阶段', 'B': '排名'})
        self.assertEqual(sheet[3], {'A': 'Decode', 'B': 2})

    def test_xlsx_totals_and_links(self):
        with ZipFile(self.export()) as book:
            self.assertIsNone(book.testzip())
            for entry in book.namelist():
                ET.fromstring(book.read(entry))
            detail, hot, summary = (read_rows(book, index) for index in (1, 2, 3))
        cols = {name: col for col, name in detail[1].items()}
        hot_cols = {name: col for col, name in hot[1].items()}
        for phase, metric in [('Prefill', 'TTFT'), ('Decode', 'TPOT')]:
            total = next(r for r in summary.values() if r.get('A') == metric)
            self.assertAlmostEqual(total['C'], sum(total[k] for k in 'DEFG'))
            entries = [r for r in hot.values() if r.get(hot_cols['阶段']) == phase]
            self.assertAlmostEqual(sum(r[hot_cols['阶段占比 %']] for r in entries), 1)
            for r in entries:
                source = detail[r[hot_cols['明细行号']]]
                self.assertEqual(source[cols['算子名']], r[hot_cols['最慢实例']])
                self.assertEqual(source[cols['阶段']], phase)
                self.assertEqual(source[cols['SP']], source[cols['TP']])

    def test_no_graph_preserves_e2e_only(self):
        with ZipFile(self.export('qwen3_8')) as book:
            rows = read_rows(book, 3)
        self.assertTrue(any(row.get('A') == '无算子图' for row in rows.values()))
        self.assertGreater(next(row['C'] for row in rows.values() if row.get('A') == 'analyze 对照'), 0)

    @unittest.skipUnless(importlib.util.find_spec('openpyxl'), '需要 dev 依赖 openpyxl')
    def test_external_excel_reader(self):
        import openpyxl
        book = openpyxl.load_workbook(self.export(), data_only=True)
        self.assertEqual(book.sheetnames, ['算子明细', '热点分析', '统计汇总'])
        self.assertEqual(book.worksheets[0].freeze_panes, 'D2')
        self.assertIsInstance(book.worksheets[1]['I2'].value, float)
        self.assertEqual(book.worksheets[0].tables.keys(), {'OperatorDetails'})
        self.assertEqual(book.worksheets[1].tables.keys(), {'HotspotAnalysis'})
        self.assertEqual(book.worksheets[2].tables.keys(), {'ProfileSummary'})
        book.close()


def test_shared_ep_profile_uses_real_requests_not_padded_slots():
    w = SIMWorker('examples/analyze_shared_ep.yaml', None, None, False)
    assert not w.issues
    pre, dec = build_profile(w)
    for phase, pool, local, seq in [(pre, 128, 32, 128), (dec, 5, 2, 1)]:
        rows = {r.op_type: r for r in phase.rows}
        send, recv = rows['dispatch'], rows['combine']
        assert send.step.pool_batch == pool and send.step.batch == local
        effective = pool * seq * 9 / 8
        assert send.outputs[0][1] == ((pool * seq * 9 + 7) // 8, 7168)
        assert recv.outputs[0][1] == (local, seq, 9, 7168)
        assert send.wire == recv.wire == effective * 7168 * 2 * 7 / 8 * send.calls
        for name, width in [('moe_gateup', 4096), ('moe_down', 2048)]:
            row = rows[name]
            assert row.flops == 2 * effective * 7168 * width * row.calls
