"""Reversible evaluator integration and matched per-object accuracy comparison."""
from contextlib import contextmanager, ExitStack
import json


@contextmanager
def patched_estimator(estimator_module, moe_class, context_factory):
    original = estimator_module.PoseEstimator
    audit = dict(estimators=0, modules=[], calls={}, packed_bytes=0)
    with ExitStack() as stack:
        class WithMoe(original):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                modules = [(name, module) for name, module in self.model.base_model.encoder.named_modules()
                           if isinstance(module, moe_class)]
                packed = stack.enter_context(context_factory(modules))
                audit['estimators'] += 1
                audit['packed_bytes'] += packed.packed_bytes
                for name, module in modules:
                    audit['modules'].append(name)
                    audit['calls'][name] = 0
                    def count(_module, _inputs, key=name):
                        audit['calls'][key] += 1
                    handle = module.register_forward_pre_hook(count)
                    stack.callback(handle.remove)
        estimator_module.PoseEstimator = WithMoe
        try:
            yield audit
        finally:
            estimator_module.PoseEstimator = original


def check_reference(reference, current):
    if (reference / 'exit_code.txt').read_text().strip() != '0':
        raise ValueError('Reference run did not exit successfully')
    old = json.loads((reference / 'provenance.json').read_text())
    if old['variant'] != 'original':
        raise ValueError('Reference must be the original model')
    keys = ('manifest_sha256', 'checkpoint_sha256', 'radio_checkpoint_sha256',
            'source_sha256', 'tf32', 'torch', 'cuda', 'gpu')
    changed = [key for key in keys if old[key] != current[key]]
    changed += ['argument:' + key for key, value in old['arguments'].items()
                if key != 'output' and current['arguments'].get(key) != value]
    if changed:
        raise ValueError('Reference conditions differ: ' + ', '.join(changed))


def compare_saved(reference, current):
    import numpy as np
    def read_run(folder):
        metrics = json.loads((folder / 'metrics.json').read_text())
        if metrics['sample_count'] != 186 or metrics['excluded_count'] != 0:
            raise ValueError('Expected 186 evaluated objects, zero exclusions')
        records = [json.loads(line) for line in (folder / 'sample_manifest.jsonl').read_text().splitlines()]
        parts = sorted((folder / 'parts').glob('*.npz'))
        keys = ('pred_affine', 'pred_size', 'gt_affine', 'gt_size', 'labels')
        arrays = {key: [] for key in keys}
        for path in parts:
            with np.load(path, allow_pickle=False) as part:
                for key in keys:
                    arrays[key].append(part[key])
        arrays = {key: np.concatenate(value) for key, value in arrays.items()}
        if len(records) != 186 or any(len(value) != 186 for value in arrays.values()):
            raise ValueError('Saved object counts differ')
        if any(not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError('Nonfinite saved arrays')
        return metrics, records, arrays
    old, old_records, a = read_run(reference)
    new, new_records, b = read_run(current)
    if old_records != new_records:
        raise ValueError('Evaluated object order/identity differs')
    for key in a:
        if a[key].shape != b[key].shape:
            raise ValueError('Saved array shape differs: ' + key)
    for key in ('gt_affine', 'gt_size', 'labels'):
        if not np.array_equal(a[key], b[key]):
            raise ValueError('Ground truth differs: ' + key)
    strict = {key: dict(passed=bool(np.allclose(a[key], b[key], rtol=1e-4, atol=1e-5)),
                        max_abs_difference=float(np.max(np.abs(a[key] - b[key]))))
              for key in ('pred_affine', 'pred_size')}
    auc_old, auc_new = (100 * m['class_means']['iou_auc'][1] for m in (old, new))
    return dict(objects=186, frames=37, original_auc50_percent=auc_old,
                moe_auc50_percent=auc_new, delta_percentage_points=auc_new-auc_old,
                strict_pose_size=strict, strict_passed=all(v['passed'] for v in strict.values()),
                rtol=1e-4, atol=1e-5,
                scope='Pose/size accuracy on two-scene subset; official evaluator disables shape reconstruction. No timing/energy claim.')
