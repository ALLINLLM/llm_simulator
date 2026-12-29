"""单卡稠密峰值公式与目录集成测试（不依赖 GPU）。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from llmsim.backends import get_gpu, load_gpu_catalog
from llmsim.backends.gpu import (
    calculate_hbm_bandwidth_gbps, calculate_peak_tflops, calculate_tensor_core_tflops,
)


class TestGPUPeaks(unittest.TestCase):
    def test_cdna5_both_fp4_shapes(self):
        for m, cycles in [(16, 4), (32, 8)]:
            peak = calculate_peak_tflops(256, 4, 2.4, m, 16, 128, cycles)
            self.assertAlmostEqual(peak, 40265.3184)
        self.assertAlmostEqual(get_gpu('MI455X').effective_tflops('fp8'), 20132.6592)

    def test_tensor_core_and_hbm_units(self):
        self.assertAlmostEqual(calculate_tensor_core_tflops(132, 4, 1.83, 512), 989.42976)
        self.assertEqual(calculate_hbm_bandwidth_gbps(8, 2048, 9.375), 19200)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            calculate_peak_tflops(256, 4, 2.4, 16, 16, 128, 0)
        with self.assertRaises(ValueError):
            calculate_tensor_core_tflops(132, 4, float('nan'), 512)
        with self.assertRaises(ValueError):
            calculate_hbm_bandwidth_gbps(8, 2048, -1)

    def test_products(self):
        for vendor, models in [('amd', ['mi300x', 'mi355x', 'mi450x', 'mi455x']),
                               ('nvidia', ['h20', 'h100', 'h200', 'b200', 'b300', 'rubin'])]:
            for name in models:
                with self.subTest(model=name):
                    gpu = get_gpu(name)
                    self.assertEqual(gpu.extra['vendor'], vendor)
                    self.assertTrue(gpu.extra['architecture'])
                    self.assertGreater(gpu.effective_tflops('bf16'), 0)
                    self.assertGreater(gpu.mem_bw_gbps, 0)
        self.assertEqual(get_gpu('mi450x').vram_per_card_gb, 288)
        self.assertEqual(get_gpu('mi455x').vram_per_card_gb, 432)
        self.assertAlmostEqual(get_gpu('mi455x').effective_tflops('fp4'), 40265.3184)
        self.assertEqual(get_gpu('rubin').effective_tflops('fp4'), 35000)
        self.assertEqual(get_gpu('rubin').effective_tflops('fp8'), 17500)
        self.assertEqual(get_gpu('h200').effective_tflops('int4'), 1978)
        with self.assertRaisesRegex(ValueError, 'FP4'):
            get_gpu('h200').effective_tflops('fp4')

    def test_yaml_override_and_vendor_mismatch(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gpu.yaml'
            cfg = 'backends:\n  demo: {vendor: amd, peak_profile: mi450_series, tflops_fp4: 123}\n'
            path.write_text(cfg)
            catalog = load_gpu_catalog(path)
            self.assertEqual(set(catalog), {'demo'})
            self.assertEqual(catalog['demo'].effective_tflops('fp4'), 123)
            self.assertEqual(catalog['demo'].effective_tflops('fp16'), 5000)
            path.write_text(cfg.replace('vendor: amd', 'vendor: nvidia'))
            with self.assertRaisesRegex(ValueError, 'nvidia/mi450_series'):
                load_gpu_catalog(path)
