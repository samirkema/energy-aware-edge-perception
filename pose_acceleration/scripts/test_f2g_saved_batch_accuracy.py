"""CPU checks for saved prediction alignment and metric replay safeguards."""
import copy
import unittest
import numpy as np

from evaluate_f2g_saved_batch import (check_identity, check_reproduction,
                                     criterion_for_predictions, validate_predictions)


class SavedAccuracyTests(unittest.TestCase):
    def test_rejects_reordered_objects_and_changed_seed(self):
        old = {key: 'same' for key in ('manifest_sha256', 'checkpoint_sha256',
               'radio_checkpoint_sha256', 'source_sha256', 'tf32', 'torch', 'cuda', 'gpu')}
        old['arguments'] = dict(seed=0, output='old')
        new = copy.deepcopy(old)
        new['arguments']['output'] = 'new'
        check_identity(old, new, [1, 2], [1, 2])
        with self.assertRaisesRegex(ValueError, 'order'):
            check_identity(old, new, [1, 2], [2, 1])
        new['arguments']['seed'] = 1
        with self.assertRaisesRegex(ValueError, 'seed'):
            check_identity(old, new, [1, 2], [1, 2])

    def test_invalid_arrays_stop_before_metrics(self):
        good = dict(pred_affine=np.eye(4)[None], pred_size=np.ones((1, 3)))
        validate_predictions(good, 1)
        for key, value in (('pred_size', np.zeros((1, 3))),
                           ('pred_size', np.full((1, 3), np.nan)),
                           ('pred_affine', np.eye(4)),
                           ('pred_affine', np.zeros((1, 4, 4)))):
            with self.subTest(key=key, shape=value.shape), self.assertRaises(ValueError):
                validate_predictions(dict(good, **{key: value}), 1)

    def test_reproduction_detects_metric_change_and_nonfinite(self):
        old = {key: np.array([0.25, 0.75]) for key in ('iou', 'degrees', 'shift_cm')}
        self.assertTrue(all(v['passed'] for v in check_reproduction(old, old).values()))
        new = copy.deepcopy(old)
        new['iou'][1] += 0.001
        self.assertFalse(check_reproduction(old, new)['iou']['passed'])
        new['iou'][0] = np.nan
        with self.assertRaises(ValueError):
            check_reproduction(old, new)

    def test_metric_mutation_cannot_change_saved_arrays_or_symmetries(self):
        prediction = dict(pred_affine=np.tile(np.eye(4), (2, 1, 1)), pred_size=np.ones((2, 3)))
        gt = dict(gt_affine=prediction['pred_affine'].copy(), gt_size=np.ones((2, 3)), labels=np.array([3, 7]))
        symmetries = [dict(any=False, x='none', y='none', z='none') for _ in range(2)]
        before = copy.deepcopy((prediction, gt, symmetries))
        labels_seen = []
        def compute(payload):
            labels_seen.append(int(payload['gt_class_labels'][0]))
            for key in ('gt_affine', 'gt_size', 'gt_class_labels', 'pred_affine', 'pred_size'):
                payload[key][...] = 42
            payload['gt_sym_labels'][0]['any'] = True
            return np.array([0.5]), np.array([1.0]), np.array([0.1])
        result = criterion_for_predictions(prediction, gt, symmetries, compute)
        self.assertEqual(labels_seen, [3, 7])
        self.assertEqual(result['iou'].tolist(), [0.5, 0.5])
        for current, previous in zip((prediction, gt), before[:2]):
            for key in current:
                np.testing.assert_array_equal(current[key], previous[key])
        self.assertEqual(symmetries, before[2])


if __name__ == '__main__':
    unittest.main(verbosity=2)
