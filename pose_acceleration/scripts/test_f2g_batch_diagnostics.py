from types import SimpleNamespace
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from f2g_batch_diagnostics import compare_traces, pose_differences, capture_stages
from trace_f2g_batch_failure import failed_indices


class DiagnosticsTests(unittest.TestCase):
    def trace(self):
        return {'block/routes': np.array([[[0, 1], [1, 2]]]),
                'block/boundary_gap': np.array([[1e-7, .2]]), 'block/output': np.ones((1, 2, 3))}

    def test_route_set_change_is_distinct_from_weight_order(self):
        ref = self.trace()
        candidate = {k: v.copy() for k, v in ref.items()}
        candidate['block/routes'][0, 0] = [1, 0]
        report = compare_traces(ref, candidate)
        self.assertEqual(report['routing']['block/routes']['changed_tokens'], 0)
        candidate['block/routes'][0, 0] = [0, 3]
        report = compare_traces(ref, candidate)
        self.assertEqual(report['routing']['block/routes']['token_indices'], [0])
        self.assertEqual(report['routing']['block/routes']['original_changed_token_gaps'], [1e-7])

    def test_invalid_stage_arrays_are_rejected(self):
        for value in (np.full((1, 2, 3), np.nan), np.ones((1, 3, 3))):
            with self.assertRaises(ValueError):
                compare_traces(self.trace(), {**self.trace(), 'block/output': value})
        with self.assertRaises(ValueError): compare_traces(self.trace(), {})

    def test_pose_units_and_rotation_angle(self):
        pose = np.tile(np.eye(4), (1, 1, 1))
        ref = dict(pred_affine=pose, pred_size=np.ones((1, 3)))
        moved = pose.copy()
        moved[0, :3, :3] = Rotation.from_euler('z', .5, degrees=True).as_matrix()
        moved[0, 0, 3] = .002
        report = pose_differences(ref, dict(pred_affine=moved, pred_size=np.ones((1, 3)) + .003))
        self.assertAlmostEqual(report['rotation_degrees'][0], .5)
        self.assertAlmostEqual(report['translation_mm'][0], 2)
        self.assertAlmostEqual(report['size_max_axis_mm'][0], 3)
        with self.assertRaises(ValueError):
            pose_differences(ref, dict(pred_affine=moved, pred_size=np.full((1, 3), np.nan)))

    def test_failed_object_union_preserves_all_fields_and_variants(self):
        summary = {'passes': {'a': {'check': {'fields': {'pose': {'failed_object_indices': [12, 137]}}}},
                              'b': {'check': {'fields': {'size': {'failed_object_indices': [12]}}}}}}
        self.assertEqual(failed_indices(summary), [12, 137])
        with self.assertRaises(ValueError): failed_indices({'passes': {}})

    def test_hooks_and_method_restore_on_exception(self):
        handles = []
        class Handle:
            removed = False
            def remove(self): self.removed = True
        class Module:
            def register_forward_hook(self, hook):
                handle = Handle(); handles.append(handle); return handle
            register_forward_pre_hook = register_forward_hook
        class Radio:
            def forward_intermediates(self, x): return x
        radio = Radio()
        names = ['base_model.radio_fusion_net', 'base_model.grouper', 'base_model.pos_embed',
                 'base_model.input_proj', 'base_model.feature_fusion', 'base_model.increase_dim',
                 'rotat_head', 'trans_head', 'size_head']
        model = SimpleNamespace(base_model=SimpleNamespace(radio_encoder=radio),
                                named_modules=lambda: [(name, Module()) for name in names])
        moe = Module(); moe.gate = Module(); moe.top_k = 2; moe.num_experts = 4
        with self.assertRaisesRegex(RuntimeError, 'body'):
            with capture_stages(model, [('block', moe)], 0, 1, SimpleNamespace(is_tensor=lambda _: False)):
                self.assertIn('forward_intermediates', vars(radio))
                raise RuntimeError('body')
        self.assertTrue(handles and all(h.removed for h in handles))
        self.assertNotIn('forward_intermediates', vars(radio))
        self.assertEqual(radio.forward_intermediates(1), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
