"""CPU tests for integration checks/order/restoration; not a TensorRT GPU test."""
import collections
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from benchmark_f2g_radio_moe import (VARIANTS, assess_predictions, compare_predictions, matched_shape_differences,
                                    point_set_differences, prepare_cached_engine, radio_sanity_v2, round_order,
                                    save_validation_predictions, strict_array)
from f2g_radio_trt import build_engine, feature_check, radio_context, replace_method, source_files
from profile_f2g_original import arguments


def prediction():
    return dict(rotation=np.eye(3), translation_m=np.array([0., 0., 1.]),
                size_m=np.array([.1, .2, .3]), points_cam_m=np.ones((4, 3)))


class ValidationTests(unittest.TestCase):
    def test_order_balances_position_and_directed_neighbors(self):
        orders = [round_order(i) for i in range(4)]
        for pos in range(4):
            self.assertEqual(set(row[pos] for row in orders), set(VARIANTS))
        neighbors = collections.Counter(pair for row in orders for pair in zip(row, row[1:]))
        self.assertEqual(len(neighbors), 12)
        self.assertTrue(all(count == 1 for count in neighbors.values()))

    def test_feature_checks_reject_scaling_even_with_identical_cosine(self):
        reference = [np.ones((1, 2, 3, 3)) for _ in range(3)]
        self.assertTrue(feature_check(reference, reference, .99, .1)['passed'])
        scaled = feature_check(reference, [x*2 for x in reference], .99, .1)
        self.assertFalse(scaled['passed'])
        self.assertAlmostEqual(scaled['layers']['layer8']['cosine'], 1)

    def test_feature_checks_reject_nan_shape_and_missing_layer(self):
        reference = [np.ones((1, 2)) for _ in range(3)]
        for broken in (np.full((1, 2), np.nan), np.ones((2, 2)), np.zeros((0, 2))):
            self.assertFalse(feature_check(reference, [broken, *reference[1:]], .99, .1)['passed'])
        with self.assertRaisesRegex(ValueError, 'three'):
            feature_check(reference, reference[:2], .99, .1)

    def test_moe_strict_check_is_distinct_from_radio_sanity(self):
        reference, candidate = prediction(), prediction()
        candidate['translation_m'][0] += .0005
        report = compare_predictions(candidate, reference)
        self.assertFalse(report['strict_passed'])
        self.assertTrue(report['sanity_passed'])
        self.assertAlmostEqual(report['differences']['translation_mm'], .5)
        candidate['translation_m'][0] = .01
        self.assertFalse(compare_predictions(candidate, reference)['sanity_passed'])

    def test_rotation_and_shape_limits(self):
        candidate = prediction()
        theta = np.deg2rad(2)
        candidate['rotation'] = np.array([[np.cos(theta), -np.sin(theta), 0],
                                          [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        report = compare_predictions(candidate, prediction())
        self.assertAlmostEqual(report['differences']['rotation_deg'], 2)
        self.assertFalse(report['sanity_passed'])
        candidate = prediction()
        candidate['points_cam_m'][:, 0] += .002
        self.assertFalse(compare_predictions(candidate, prediction())['sanity_passed'])

    def test_invalid_predictions_and_strict_arrays(self):
        candidate = prediction()
        candidate['size_m'][0] = -1
        with self.assertRaisesRegex(ValueError, 'positive'):
            compare_predictions(candidate, prediction())
        candidate = prediction()
        candidate['rotation'] = np.zeros((3, 3))
        with self.assertRaisesRegex(ValueError, 'rotation'):
            compare_predictions(candidate, prediction())
        candidate = prediction()
        candidate['points_cam_m'] = np.ones((3, 3))
        with self.assertRaisesRegex(ValueError, 'shapes'):
            compare_predictions(candidate, prediction())
        self.assertFalse(strict_array([np.nan], [1])['passed'])
        self.assertFalse(strict_array([], [])['passed'])
        self.assertTrue(compare_predictions(prediction(), prediction())['strict_passed'])


class ShapeDiagnosticTests(unittest.TestCase):
    def test_permutation_passes_bijection_but_retains_legacy_failure(self):
        original = prediction()
        original['points_cam_m'] = np.array([[0., 0., 1.], [.1, 0., 1.], [.2, 0., 1.]])
        permuted = deepcopy(original)
        permuted['points_cam_m'] = original['points_cam_m'][::-1].copy()
        report = compare_predictions(permuted, original)
        self.assertFalse(report['sanity_passed'])
        self.assertEqual(report['failed_sanity_fields'], ['shape_rms_mm'])
        diagnostic = point_set_differences(permuted['points_cam_m'], original['points_cam_m'])
        self.assertEqual(diagnostic['symmetric_rms_mm'], 0)
        self.assertEqual(diagnostic['hausdorff_mm'], 0)
        self.assertTrue(diagnostic['diagnostic_only'])
        revised = radio_sanity_v2(report, permuted, original)
        self.assertTrue(revised['passed'])
        self.assertEqual(revised['shape_matching']['shape_matched_rms_mm'], 0)
        self.assertFalse(report['strict_passed'])  # Strict MoE comparison is unchanged.

    def test_bijection_detects_density_change_hidden_by_nearest_neighbors(self):
        a = np.array([[0., 0., 0.], [0., 0., 0.], [.1, 0., 0.]])
        b = np.array([[0., 0., 0.], [.1, 0., 0.], [.1, 0., 0.]])
        self.assertEqual(point_set_differences(a, b)['symmetric_rms_mm'], 0)
        matched = matched_shape_differences(a, b)
        self.assertAlmostEqual(matched['shape_matched_rms_mm'], 100 / np.sqrt(3))
        self.assertEqual(matched['matched_points_over_1mm'], 1)
        candidate, reference = prediction(), prediction()
        candidate['points_cam_m'], reference['points_cam_m'] = a, b
        self.assertFalse(radio_sanity_v2(compare_predictions(candidate, reference), candidate, reference)['passed'])
        with self.assertRaisesRegex(ValueError, 'equal nonempty'):
            matched_shape_differences(a, b[:2])

    def test_one_mm_limit_is_not_relaxed_by_new_correspondence(self):
        candidate, reference = prediction(), prediction()
        candidate['points_cam_m'][:, 0] += .001008
        report = radio_sanity_v2(compare_predictions(candidate, reference), candidate, reference)
        self.assertFalse(report['passed'])
        self.assertEqual(report['failed_fields'], ['shape_matched_rms_mm'])

    def test_point_set_shift_and_collapse_are_detected_in_both_directions(self):
        cloud = np.array([[0., 0., 1.], [.1, 0., 1.], [.2, 0., 1.]])
        shifted = point_set_differences(cloud + [0., 0., .002], cloud)
        self.assertAlmostEqual(shifted['symmetric_rms_mm'], 2)
        self.assertAlmostEqual(shifted['hausdorff_mm'], 2)
        collapsed = point_set_differences(np.repeat(cloud[:1], 3, axis=0), cloud)
        self.assertEqual(collapsed['actual_to_reference_rms_mm'], 0)
        self.assertGreater(collapsed['reference_to_actual_rms_mm'], 100)
        with patch.dict(sys.modules, {'scipy.spatial': None}):
            fallback = point_set_differences(cloud + [0., 0., .002], cloud)
        self.assertAlmostEqual(fallback['symmetric_rms_mm'], shifted['symmetric_rms_mm'])
        self.assertEqual(fallback['backend'], 'numpy.chunked_exact')
        with self.assertRaisesRegex(ValueError, 'Invalid point cloud'):
            point_set_differences([[np.nan, 0, 0]], cloud)

    def test_all_seeds_are_assessed_and_raw_predictions_survive_failure(self):
        seeds = [0, 1, 2]
        predictions = {variant: {seed: prediction() for seed in seeds} for variant in VARIANTS}
        for variant in ('radio', 'both'):
            for seed in seeds:
                predictions[variant][seed]['points_cam_m'][:, 0] += .002
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            artifact = save_validation_predictions(predictions, output)
            reports, failures = assess_predictions(predictions, seeds)
            self.assertEqual(len(reports), 12)
            self.assertEqual(len(failures), 6)
            self.assertIn('both_vs_moe/seed=2', failures)
            self.assertTrue(reports['both_vs_radio/seed=2']['strict_passed'])
            with np.load(output / artifact['path'], allow_pickle=False) as arrays:
                self.assertEqual(len(arrays.files), 48)
                np.testing.assert_array_equal(arrays['radio__seed_0__points_cam_m'],
                                              predictions['radio'][0]['points_cam_m'])
            self.assertTrue((output / 'prediction_comparisons.json').is_file())


class BuilderTests(unittest.TestCase):
    def fake_trt(self):
        trt = MagicMock()
        builder = trt.Builder.return_value
        profile = builder.create_optimization_profile.return_value
        profile.set_shape.return_value = None  # Actual TensorRT 10.9 Python contract.
        profile.get_shape.return_value = [(1, 3, 336, 336)] * 3
        builder.create_builder_config.return_value.add_optimization_profile.return_value = 0
        builder.build_serialized_network.return_value = b'engine fixture'
        trt.OnnxParser.return_value.parse_from_file.return_value = True
        return trt, builder, profile

    def test_none_setter_return_and_profile_index_zero_build_successfully(self):
        trt, builder, profile = self.fake_trt()
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, tensorrt=trt):
            path = Path(directory) / 'radio.engine'
            build_engine(None, Path(directory) / 'radio.onnx', path, 336, 2, 'fp16')
            self.assertEqual(path.read_bytes(), b'engine fixture')
            self.assertFalse(path.with_suffix('.tmp.engine').exists())
        profile.set_shape.assert_called_once_with('rgb', *[(1, 3, 336, 336)] * 3)
        builder.build_serialized_network.assert_called_once()

    def test_invalid_profile_or_negative_index_stops_before_build(self):
        for failure in ('shape', 'validity', 'index'):
            trt, builder, profile = self.fake_trt()
            if failure == 'shape':
                profile.get_shape.return_value = []
            elif failure == 'validity':
                profile.__bool__.return_value = False
            else:
                builder.create_builder_config.return_value.add_optimization_profile.return_value = -1
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory, \
                 patch.dict(sys.modules, tensorrt=trt):
                path = Path(directory) / 'radio.engine'
                with self.assertRaisesRegex(RuntimeError, 'input profile'):
                    build_engine(None, Path(directory) / 'radio.onnx', path, 336, 2, 'fp16')
                self.assertFalse(path.exists())
            builder.build_serialized_network.assert_not_called()

    def test_setter_exception_is_preserved(self):
        trt, builder, profile = self.fake_trt()
        profile.set_shape.side_effect = RuntimeError('inconsistent min shape')
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, tensorrt=trt):
            with self.assertRaisesRegex(RuntimeError, 'inconsistent min shape'):
                build_engine(None, Path(directory) / 'radio.onnx', Path(directory) / 'radio.engine', 336, 2, 'fp16')
        builder.build_serialized_network.assert_not_called()

    def test_fp32_mode_does_not_enable_fp16_or_tf32(self):
        trt, builder, _ = self.fake_trt()
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, tensorrt=trt):
            build_engine(None, Path(directory) / 'radio.onnx', Path(directory) / 'radio.engine', 336, 2, 'fp32')
        config = builder.create_builder_config.return_value
        config.set_flag.assert_not_called()
        config.clear_flag.assert_called_once_with(trt.BuilderFlag.TF32)


class RestorationTests(unittest.TestCase):
    def test_loaded_model_never_builds_missing_engine_and_hook_is_restored(self):
        import f2g_radio_trt as adapter
        original_builder = adapter.build_engine
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'radio.engine'
            def prepare(*unused):
                adapter.build_engine(None, root / 'radio.onnx', path, 336, 2, 'fp32')
                return path
            with patch('benchmark_f2g_radio_moe.prepare_engine', side_effect=prepare):
                for state in ('missing', 'empty', 'ready'):
                    if state != 'missing':
                        path.write_bytes(b'' if state == 'empty' else b'cached engine')
                    with self.subTest(state=state):
                        if state == 'ready':
                            self.assertEqual(prepare_cached_engine(None, None, None, root, None), path)
                        else:
                            with self.assertRaisesRegex(RuntimeError, '--build-from-run'):
                                prepare_cached_engine(None, None, None, root, None)
                        self.assertIs(adapter.build_engine, original_builder)

    def test_inherited_and_instance_method_restore_after_exception(self):
        class Toy:
            def forward(self):
                return 'original'
        for instance_override in (False, True):
            obj = Toy()
            if instance_override:
                obj.forward = lambda: 'instance'
            previous = vars(obj).get('forward')
            with self.assertRaisesRegex(RuntimeError, 'failure'):
                with replace_method(obj, 'forward', lambda: 'temporary'):
                    self.assertEqual(obj.forward(), 'temporary')
                    raise RuntimeError('failure')
            self.assertEqual(obj.forward(), 'instance' if instance_override else 'original')
            if instance_override:
                self.assertIs(obj.forward, previous)
            else:
                self.assertNotIn('forward', vars(obj))

    def test_radio_device_and_forward_restore_after_load_or_body_failure(self):
        class Radio:
            device = 'cuda:0'
            def to(self, device):
                self.device = device
                return self
            def forward_intermediates(self):
                return 'original'
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda *a: None, empty_cache=lambda: None))
        radio = Radio()
        with patch('f2g_radio_trt.RadioRunner', side_effect=RuntimeError('load failure')):
            with self.assertRaisesRegex(RuntimeError, 'load failure'):
                with radio_context(radio, 'unused', 'cuda:0', 336, fake_torch):
                    self.fail('must not enter')
        self.assertEqual(radio.device, 'cuda:0')
        with patch('f2g_radio_trt.RadioRunner', return_value=SimpleNamespace(forward_intermediates=lambda: 'trt')):
            with self.assertRaisesRegex(RuntimeError, 'body failure'):
                with radio_context(radio, 'unused', 'cuda:0', 336, fake_torch):
                    self.assertEqual(radio.device, 'cpu')
                    self.assertEqual(radio.forward_intermediates(), 'trt')
                    raise RuntimeError('body failure')
        self.assertEqual(radio.device, 'cuda:0')
        self.assertEqual(radio.forward_intermediates(), 'original')
        self.assertNotIn('forward_intermediates', vars(radio))

    def test_unreviewed_source_revision_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'source'
            (source/'evaluation/bench').mkdir(parents=True)
            (source/'evaluation/bench/pose_trt.py').write_text('')
            (root/'commit.txt').write_text('not-reviewed')
            with self.assertRaisesRegex(RuntimeError, 'Unexpected teammate revision'):
                source_files(source)

    def test_four_way_cli_is_separate_from_previous_benchmark(self):
        args = arguments(['--radio-moe-ab', '--teammate-source', 'source', '--trace-iterations', '0'])
        self.assertTrue(args.radio_moe_ab)
        self.assertFalse(args.moe_ab)
        self.assertEqual(args.radio_trt_mode, 'fp16')
        self.assertEqual(arguments(['--moe-ab', '--trace-iterations', '0']).radio_moe_ab, False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
