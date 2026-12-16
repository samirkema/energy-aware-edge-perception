"""CPU tests for diagnostic isolation/restoration; no GPU timing validation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import profile_f2g_bottlenecks as detail


def prediction():
    return dict(rotation=np.eye(3), translation_m=np.zeros(3),
                size_m=np.ones(3), points_cam_m=np.zeros((5, 3)))


class DetailTests(unittest.TestCase):
    def test_prediction_checks_detect_missing_shape_nan_and_difference(self):
        ref = prediction()
        detail.check_prediction(ref, prediction())
        for kind in ('missing', 'shape', 'nan', 'value'):
            candidate = prediction()
            if kind == 'missing':
                del candidate['rotation']
            elif kind == 'shape':
                candidate['points_cam_m'] = np.zeros((4, 3))
            else:
                candidate['translation_m'][0] = np.nan if kind == 'nan' else 1
            with self.subTest(kind=kind), self.assertRaises(AssertionError):
                detail.check_prediction(ref, candidate)

    def test_hook_profiles_only_combined_after_timing_and_restores(self):
        events = []
        def timed(*args):
            events.append(args[4])
            return ('rows', 'report')
        def run(*args):
            ranges = SimpleNamespace()
            detail.benchmark.install_ranges(ranges, 'estimator')
            self.assertEqual(ranges._bottleneck_estimator, 'estimator')
            for name in ('round-01-both', 'components-original', 'components-both'):
                result = detail.benchmark.run_pass(None, None, 1, None, name, ranges)
                self.assertEqual(result, ('rows', 'report'))
        with patch.object(detail.original, 'arguments', return_value=SimpleNamespace(radio_moe_ab=True, radio_trt_mode='fp32')), \
             patch.object(detail.original, 'main', side_effect=run), \
             patch.object(detail.benchmark, 'run_pass', side_effect=timed) as base, \
             patch.object(detail.benchmark, 'install_ranges') as install, \
             patch.object(detail, 'collect_details', side_effect=lambda *a: events.append('detail')):
            detail.main([])
            self.assertIs(detail.benchmark.run_pass, base)
            self.assertIs(detail.benchmark.install_ranges, install)
        self.assertEqual(events, ['round-01-both', 'components-original', 'components-both', 'detail'])

    def test_hook_restores_on_failure_and_rejects_wrong_mode(self):
        with patch.object(detail.original, 'arguments', return_value=SimpleNamespace(radio_moe_ab=True, radio_trt_mode='fp32')), \
             patch.object(detail.original, 'main', side_effect=RuntimeError('failure')):
            before = (detail.benchmark.run_pass, detail.benchmark.install_ranges)
            with self.assertRaisesRegex(RuntimeError, 'failure'):
                detail.main([])
            self.assertEqual(before, (detail.benchmark.run_pass, detail.benchmark.install_ranges))
        with patch.object(detail.original, 'arguments', return_value=SimpleNamespace(radio_moe_ab=True, radio_trt_mode='fp16')):
            with self.assertRaises(SystemExit):
                detail.main([])

    def test_cpu_profile_survives_unavailable_trace_and_restores_preprocess(self):
        estimator = SimpleNamespace(preprocess=lambda: sum(range(10)))
        previous = estimator.preprocess
        ranges = SimpleNamespace(begin=lambda: None, trace=False, _bottleneck_estimator=estimator)
        torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None),
                                profiler=SimpleNamespace(ProfilerActivity=SimpleNamespace(CPU='cpu', CUDA='cuda'),
                                                         profile=lambda **kw: (_ for _ in ()).throw(RuntimeError('CUPTI'))))
        def predict():
            estimator.preprocess()
            return prediction()
        with tempfile.TemporaryDirectory() as directory:
            detail.collect_details(predict, torch, Path(directory), ranges, cpu_iterations=2, trace_iterations=1)
            result = json.loads((Path(directory) / 'bottleneck_status.json').read_text())
            self.assertEqual(result['prediction_check'], 'PASS')
            self.assertEqual(result['trace']['status'], 'UNAVAILABLE')
            self.assertEqual(len(result['trace']['attempts']), 2)
            self.assertTrue((Path(directory) / 'preprocess.prof').is_file())
            self.assertTrue(json.loads((Path(directory) / 'preprocess_calls.json').read_text()))
        self.assertIs(estimator.preprocess, previous)
        self.assertFalse(ranges.trace)


if __name__ == '__main__':
    unittest.main(verbosity=2)
