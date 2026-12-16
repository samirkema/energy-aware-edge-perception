"""CPU regression checks for combined evaluator integration; no GPU claims."""
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np

from f2g_accuracy_radio import validation_gate, patched_radio_estimator, compare_combined
from f2g_accuracy_moe import patched_estimator
from f2g_radio_trt import replace_method


def reference():
    info = dict(identity=dict(mode='fp32', tf32=False, batch=1))
    integration = dict(radio_trt_mode='fp32', seeds=[0, 1, 2])
    correctness = dict(status='PASS_SANITY_ONLY', failed_comparisons=[], feature_checks={}, comparisons={})
    for seed in integration['seeds']:
        correctness['feature_checks'][str(seed)] = dict(passed=True)
        for name in ('moe_vs_original', 'both_vs_radio', 'radio_vs_original', 'both_vs_moe'):
            correctness['comparisons'][f'{name}/seed={seed}'] = dict(strict_passed=True, radio_sanity_v2=dict(passed=True))
    return info, correctness, integration, dict(status='COMPARISON_COMPLETE', issues=[])


class CombinedAccuracyTests(unittest.TestCase):
    def test_rejects_fp16_review_and_missing_prediction_checks(self):
        validation_gate(*reference())
        for mutation in (
            lambda r: r[0]['identity'].update(mode='fp16'),
            lambda r: r[0]['identity'].update(tf32=True),
            lambda r: r[3].update(status='REVIEW'),
            lambda r: r[1]['feature_checks']['1'].update(passed=False),
            lambda r: r[1]['comparisons'].pop('both_vs_moe/seed=2'),
            lambda r: r[1]['comparisons']['both_vs_radio/seed=0'].update(strict_passed=False),
        ):
            data = reference()
            mutation(data)
            with self.assertRaises(ValueError):
                validation_gate(*data)

    def test_radio_and_moe_are_both_active_and_restored_after_failure(self):
        class Moe:
            def register_forward_pre_hook(self, hook):
                self.hook = hook
                return SimpleNamespace(remove=lambda: del_hook(self))
        def del_hook(module):
            del module.hook
        module = Moe()
        radio = SimpleNamespace(forward_intermediates=lambda x: 'original')
        class Original:
            def __init__(self):
                self.config, self.device = dict(image_size=336), 'cuda:0'
                self.model = SimpleNamespace(base_model=SimpleNamespace(radio_encoder=radio,
                    encoder=SimpleNamespace(named_modules=lambda: [('moe', module)])))
        owner = SimpleNamespace(PoseEstimator=Original)
        active = []
        @contextmanager
        def radio_factory(*args):
            active.append('radio')
            with replace_method(radio, 'forward_intermediates', lambda x: 'optimized'):
                try:
                    yield
                finally:
                    active.remove('radio')
        @contextmanager
        def moe_factory(modules):
            active.append('moe')
            try:
                yield SimpleNamespace(packed_bytes=256)
            finally:
                active.remove('moe')
        with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
            with patched_radio_estimator(owner, Path('engine'), 336, None, radio_factory, replace_method) as ra:
                with patched_estimator(owner, Moe, moe_factory) as ma:
                    owner.PoseEstimator()
                    self.assertEqual(active, ['radio', 'moe'])
                    self.assertEqual(radio.forward_intermediates(SimpleNamespace(shape=(1, 3, 336, 336))), 'optimized')
                    module.hook(module, ())
                    self.assertEqual(ra['calls'], 1)
                    self.assertEqual(ma['calls'], {'moe': 1})
                    raise RuntimeError('evaluation failed')
        self.assertIs(owner.PoseEstimator, Original)
        self.assertEqual(radio.forward_intermediates(None), 'original')
        self.assertFalse(active)
        self.assertFalse(hasattr(module, 'hook'))

    def test_crop_mismatch_restores_estimator(self):
        class Original:
            def __init__(self):
                self.config = dict(image_size=224)
        owner = SimpleNamespace(PoseEstimator=Original)
        with self.assertRaisesRegex(ValueError, 'crop size'):
            with patched_radio_estimator(owner, Path('engine'), 336, None):
                owner.PoseEstimator()
        self.assertIs(owner.PoseEstimator, Original)

    def test_accuracy_delta_is_reported_even_when_strict_equivalence_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp)/'old', Path(tmp)/'new'
            records = [dict(frame=str(i % 37), object_id=str(i)) for i in range(186)]
            arrays = dict(pred_affine=np.tile(np.eye(4), (186, 1, 1)), pred_size=np.ones((186, 3)),
                          gt_affine=np.tile(np.eye(4), (186, 1, 1)), gt_size=np.ones((186, 3)), labels=np.zeros(186))
            for folder, auc in ((old, .28), (new, .27)):
                (folder/'parts').mkdir(parents=True)
                (folder/'sample_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
                (folder/'metrics.json').write_text(json.dumps(dict(sample_count=186, excluded_count=0, class_means={'iou_auc':[0,auc,0]})), encoding='utf-8')
                changed = {key: value.copy() for key, value in arrays.items()}
                if folder == new:
                    changed['pred_size'][0, 0] += .01
                np.savez(folder/'parts/000000.npz', **changed)
            result = compare_combined(old, new)
            self.assertAlmostEqual(result['delta_percentage_points'], -1)
            self.assertEqual(result['combined_auc50_percent'], 27)
            self.assertFalse(result['strict_passed'])
            self.assertEqual(result['status'], 'ACCURACY_MEASURED')
            self.assertNotIn('moe_auc50_percent', result)


if __name__ == '__main__':
    unittest.main(verbosity=2)
