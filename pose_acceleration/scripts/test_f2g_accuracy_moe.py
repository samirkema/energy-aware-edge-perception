"""CPU regression checks for evaluator integration and saved prediction matching."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
from f2g_accuracy_moe import patched_estimator, compare_saved, check_reference


class AccuracyTests(unittest.TestCase):
    def test_estimator_hooks_and_adapter_restore_on_failure(self):
        class Moe:
            def __init__(self):
                self.hooks = []
            def register_forward_pre_hook(self, hook):
                self.hooks.append(hook)
                return SimpleNamespace(remove=lambda: self.hooks.remove(hook))
        module = Moe()
        class Original:
            def __init__(self):
                self.model = SimpleNamespace(base_model=SimpleNamespace(
                    encoder=SimpleNamespace(named_modules=lambda: [('moe', module)])))
        owner = SimpleNamespace(PoseEstimator=Original)
        active = []
        @contextmanager
        def adapter(modules):
            self.assertEqual(modules, [('moe', module)])
            active.append(True)
            try:
                yield SimpleNamespace(packed_bytes=256)
            finally:
                active.pop()
        with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
            with patched_estimator(owner, Moe, adapter) as audit:
                owner.PoseEstimator()
                module.hooks[0](module, ())
                self.assertEqual(audit['calls'], {'moe': 1})
                self.assertTrue(active)
                raise RuntimeError('evaluation failed')
        self.assertIs(owner.PoseEstimator, Original)
        self.assertFalse(module.hooks)
        self.assertFalse(active)

    def test_reference_rejects_changed_conditions(self):
        data = dict(variant='original', arguments={'output':'old','seed':0},
                    **{key: 'same' for key in ('manifest_sha256','checkpoint_sha256',
                       'radio_checkpoint_sha256','source_sha256','tf32','torch','cuda','gpu')})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'exit_code.txt').write_text('0')
            (p/'provenance.json').write_text(json.dumps(data))
            current = dict(data, arguments={'output':'new','seed':0})
            check_reference(p, current)
            current['arguments']['seed'] = 1
            with self.assertRaisesRegex(ValueError, 'argument:seed'):
                check_reference(p, current)

    def test_saved_comparison_checks_predictions_identity_and_ground_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'a', Path(tmp)/'b'
            arrays = dict(pred_affine=np.tile(np.eye(4),(186,1,1)), pred_size=np.ones((186,3)),
                          gt_affine=np.tile(np.eye(4),(186,1,1)), gt_size=np.ones((186,3)),
                          labels=np.zeros(186))
            records = [dict(frame=str(i%37), object_id=str(i)) for i in range(186)]
            for folder in (a,b):
                (folder/'parts').mkdir(parents=True)
                (folder/'sample_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
                (folder/'metrics.json').write_text(json.dumps(dict(sample_count=186,excluded_count=0,
                                                                  class_means={'iou_auc':[0,.25,0]})))
                np.savez(folder/'parts/000000.npz', **arrays)
            self.assertTrue(compare_saved(a,b)['strict_passed'])
            altered = {k:v.copy() for k,v in arrays.items()}
            altered['pred_size'][0,0] += .01
            np.savez(b/'parts/000000.npz', **altered)
            self.assertFalse(compare_saved(a,b)['strict_passed'])
            altered['gt_size'][0,0] += .1
            np.savez(b/'parts/000000.npz', **altered)
            with self.assertRaisesRegex(ValueError,'Ground truth'):
                compare_saved(a,b)
            np.savez(b/'parts/000000.npz', **arrays)
            (b/'sample_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in reversed(records)))
            with self.assertRaisesRegex(ValueError,'order/identity'):
                compare_saved(a,b)


if __name__ == '__main__':
    unittest.main(verbosity=2)
