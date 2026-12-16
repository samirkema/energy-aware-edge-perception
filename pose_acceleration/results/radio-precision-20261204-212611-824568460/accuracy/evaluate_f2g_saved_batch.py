"""Evaluate saved batch predictions with the official CPU pose/size metrics."""
from argparse import ArgumentParser
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import traceback

import numpy as np


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_predictions(arrays, count):
    for key, shape in (('pred_affine', (count, 4, 4)), ('pred_size', (count, 3))):
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError('Invalid saved prediction: ' + key)
    if not np.all(arrays['pred_size'] > 0):
        raise ValueError('Nonpositive predicted size')
    if not np.array_equal(arrays['pred_affine'][:, 3], np.tile([0, 0, 0, 1], (count, 1))):
        raise ValueError('Invalid affine bottom row')


def check_identity(old, new, old_records, new_records):
    if old_records != new_records:
        raise ValueError('Saved object identity/order differs')
    for key in ('manifest_sha256', 'checkpoint_sha256', 'radio_checkpoint_sha256',
                'source_sha256', 'tf32', 'torch', 'cuda', 'gpu'):
        if old[key] != new[key]:
            raise ValueError('Saved provenance differs: ' + key)
    for key, value in old['arguments'].items():
        if key != 'output' and new['arguments'].get(key) != value:
            raise ValueError('Saved inference argument differs: ' + key)


def check_reproduction(saved, recomputed):
    report = {}
    for key in ('iou', 'degrees', 'shift_cm'):
        a, b = saved[key], recomputed[key]
        if a.shape != b.shape or not np.isfinite(b).all():
            raise ValueError('Invalid recomputed baseline criterion: ' + key)
        report[key] = dict(passed=bool(np.allclose(a, b, rtol=1e-8, atol=1e-8)),
                           max_abs_difference=float(np.max(np.abs(a - b))))
    return report


def criterion_for_predictions(prediction, ground_truth, symmetries, compute):
    count = len(ground_truth['labels'])
    result = {key: [] for key in ('iou', 'degrees', 'shift_cm')}
    # Match the official batch-1 evaluation's per-object metric calls. Copies
    # prevent symmetry calibration from mutating saved GT or predictions.
    for index in range(count):
        sl = slice(index, index + 1)
        payload = dict(gt_affine=ground_truth['gt_affine'][sl].copy(),
                       gt_size=ground_truth['gt_size'][sl].copy(),
                       gt_class_labels=ground_truth['labels'][sl].copy(),
                       gt_sym_labels=[dict(symmetries[index])],
                       pred_affine=prediction['pred_affine'][sl].copy(),
                       pred_size=prediction['pred_size'][sl].copy())
        values = compute(payload)
        if len(values) != 3:
            raise ValueError('Unexpected official criterion return')
        for key, value in zip(result, values):
            value = np.asarray(value)
            if value.shape != (1,) or not np.isfinite(value).all():
                raise ValueError('Invalid official metric: ' + key)
            result[key].append(value)
        if (index + 1) % 20 == 0 or index + 1 == count:
            print(f'  evaluated {index + 1}/{count} objects', flush=True)
    return {key: np.concatenate(value) for key, value in result.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'batch-run', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        raise ValueError('Use a fresh output directory')
    summary = dict(status='STARTING', numerical_acceptance='REVIEW_UNCHANGED',
                   energy=None, timing=None, candidates={},
                   scope='Saved pose/size predictions on 37 frames / 186 objects; no shape reconstruction or full-test claim')
    try:
        shutil.copy2(__file__, output / Path(__file__).name)
        baseline, candidate = args.baseline.resolve(), args.batch_run.resolve()
        evaluation = baseline / 'evaluation'
        if (baseline / 'exit_code.txt').read_text().strip() != '0':
            raise ValueError('Original evaluation was unsuccessful')
        old, new = read(baseline / 'provenance.json'), read(candidate / 'provenance.json')
        rows = records(evaluation / 'sample_manifest.jsonl')
        check_identity(old, new, rows, records(candidate / 'sample_manifest.jsonl'))
        if len(rows) != 186 or len({r['frame'] for r in rows}) != 37:
            raise ValueError('Expected the fixed 37-frame / 186-object subset')
        saved_metrics, config = read(evaluation / 'metrics.json'), read(evaluation / 'run.json')
        if saved_metrics['sample_count'] != 186 or saved_metrics['excluded_count'] != 0:
            raise ValueError('Expected all 186 objects without exclusions')
        meta_path = args.root / 'examples/rope/raw/Meta/real_obj_meta.json'
        metric_path = args.root / 'src/f2g_pose/metrics.py'
        if digest(meta_path) != config['object_meta_sha256']:
            raise ValueError('Object symmetry metadata differs from the original evaluation')
        if digest(metric_path) != old['source_sha256']['metrics.py']:
            raise ValueError('Official metrics source differs from the original evaluation')
        packages = {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'cutoop')}
        for name, version in packages.items():
            if version != config['environment']['packages'][name]:
                raise ValueError('Metric dependency version differs: ' + name)
        # Load the checked standalone module, avoiding F2G model imports.
        spec = importlib.util.spec_from_file_location('checked_f2g_metrics', metric_path)
        metrics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metrics)
        from cutoop.obj_meta import ObjectMetaData
        metadata = ObjectMetaData.load_json(str(meta_path))
        symmetries = []
        for row in rows:
            symmetry = metadata.instance_dict[row['object_id']].tag.symmetry
            symmetries.append(dict(any=bool(symmetry.any), x=symmetry.x, y=symmetry.y, z=symmetry.z))
        parts = sorted((evaluation / 'parts').glob('*.npz'))
        keys = ('pred_affine', 'pred_size', 'gt_affine', 'gt_size', 'labels', 'iou', 'degrees', 'shift_cm')
        chunks = {key: [] for key in keys}
        for path in parts:
            with np.load(path, allow_pickle=False) as archive:
                for key in keys:
                    chunks[key].append(archive[key])
        arrays = {key: np.concatenate(values) for key, values in chunks.items()}
        if any(len(a) != 186 or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Invalid original arrays/counts')
        if not np.array_equal(arrays['labels'], [row['class_label'] for row in rows]):
            raise ValueError('Ground-truth class order differs from manifest')
        validate_predictions(arrays, 186)
        paths = [candidate / f'{variant}-capacity-{capacity}.npz'
                 for variant in ('radio', 'both') for capacity in (1, 2, 4, 8, 16)]
        inputs = parts + paths + [baseline / 'provenance.json', evaluation / 'metrics.json',
                 evaluation / 'run.json', evaluation / 'sample_manifest.jsonl',
                 candidate / 'provenance.json', candidate / 'summary.json',
                 candidate / 'sample_manifest.jsonl', meta_path, metric_path]
        write(output / 'provenance.json', dict(baseline=str(baseline), batch_run=str(candidate),
              input_sha256={str(p): digest(p) for p in inputs}, packages=packages,
              script_sha256=digest(Path(__file__)), source_numerical_status=read(candidate / 'summary.json')['status']))
        shutil.copy2(evaluation / 'sample_manifest.jsonl', output / 'sample_manifest.jsonl')
        shutil.copy2(metric_path, output / 'official_metrics.py')
        write(output / 'symmetries.json', symmetries)
        print('Recomputing original metrics before evaluating candidates...', flush=True)
        reference = criterion_for_predictions(arrays, arrays, symmetries, metrics.compute_criterion)
        report = check_reproduction(arrays, reference)
        write(output / 'baseline_reproduction.json', report)
        if not all(item['passed'] for item in report.values()):
            raise ValueError('Original per-object metrics failed reproduction; candidates not evaluated')
        original = metrics.summarize(arrays['labels'], reference['iou'], reference['degrees'], reference['shift_cm'])
        for key, value in original['class_means'].items():
            if not np.allclose(value, saved_metrics['class_means'][key], rtol=1e-8, atol=1e-8):
                raise ValueError('Original aggregate metric failed reproduction: ' + key)
        write(output / 'original_metrics.json', original)
        np.savez_compressed(output / 'original_criteria.npz', **reference, labels=arrays['labels'])
        auc_original = 100 * original['class_means']['iou_auc'][1]
        summary['original_auc50_percent'] = auc_original
        for path in paths:
            print(f'Evaluating {path.stem} (CPU metrics only)...', flush=True)
            with np.load(path, allow_pickle=False) as archive:
                prediction = {key: archive[key] for key in ('pred_affine', 'pred_size')}
            validate_predictions(prediction, 186)
            criterion = criterion_for_predictions(prediction, arrays, symmetries, metrics.compute_criterion)
            result = metrics.summarize(arrays['labels'], criterion['iou'], criterion['degrees'], criterion['shift_cm'])
            write(output / (path.stem + '-metrics.json'), result)
            np.savez_compressed(output / (path.stem + '-criteria.npz'), **criterion, labels=arrays['labels'])
            delta = {key: criterion[key] - reference[key] for key in reference}
            write(output / (path.stem + '-per-object-delta.json'), [dict(index=i, **rows[i],
                  **{key + '_delta': float(value[i]) for key, value in delta.items()}) for i in range(186)])
            auc = 100 * result['class_means']['iou_auc'][1]
            summary['candidates'][path.stem] = dict(sample_count=186, excluded_count=0,
                auc50_percent=auc, delta_percentage_points=auc-auc_original,
                per_object_delta={key: dict(mean=float(value.mean()), min=float(value.min()),
                                           max=float(value.max())) for key, value in delta.items()})
            write(output / 'summary.json', summary)
            print(f'  AUC50: {auc:.8f}%; delta: {auc-auc_original:+.8f} percentage points', flush=True)
        summary['status'] = 'ACCURACY_MEASURED_NOT_ACCEPTANCE'
        summary['note'] = 'Discrete AUC may hide small changes. Numerical REVIEW remains; no accuracy-loss margin was predefined.'
        print('Saved accuracy comparison. Numerical REVIEW remains; no timing or energy measured.', flush=True)
    except Exception:
        summary['status'] = 'ERROR'
        summary['error'] = traceback.format_exc()
        raise
    finally:
        write(output / 'summary.json', summary)


if __name__ == '__main__':
    main()
