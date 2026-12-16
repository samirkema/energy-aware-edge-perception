"""O1: official CPU AUC50 for each reduced-precision prediction file, and the fixed accept/reject decision.

Same official metric path, symmetry metadata and checks as evaluate_f2g_saved_batch.py (step 5D);
reproduces the original per-object metrics first. Decision: accept if AUC50 drops by at most
f2g_radio_precision.MARGIN_PP points from the FP32 original, with all 186 objects evaluated.
"""
from argparse import ArgumentParser
import importlib.metadata
import importlib.util
from pathlib import Path
import shutil
import traceback

import numpy as np
from evaluate_f2g_saved_batch import (read, write, digest, records, validate_predictions, check_identity,
                                      check_reproduction, criterion_for_predictions)
from f2g_radio_precision import MODES, MARGIN_PP, decide


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'predictions', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', margin_percentage_points=MARGIN_PP, candidates={}, energy=None, timing=None,
                   rule='Accept if FP32-original AUC50 minus candidate AUC50 <= margin, 186 evaluated, 0 excluded (fixed before running)')
    try:
        for name in (Path(__file__).name, 'f2g_radio_precision.py', 'evaluate_f2g_saved_batch.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        baseline, candidate = args.baseline.resolve(), args.predictions.resolve()
        evaluation = baseline / 'evaluation'
        if (baseline / 'exit_code.txt').read_text().strip() != '0':
            raise ValueError('Original evaluation was unsuccessful')
        old, new = read(baseline / 'provenance.json'), read(candidate / 'provenance.json')
        rows = records(evaluation / 'sample_manifest.jsonl')
        check_identity(old, new, rows, records(candidate / 'sample_manifest.jsonl'))
        saved_metrics, config = read(evaluation / 'metrics.json'), read(evaluation / 'run.json')
        if len(rows) != 186 or saved_metrics['sample_count'] != 186 or saved_metrics['excluded_count'] != 0:
            raise ValueError('Expected all 186 objects without exclusions')
        meta_path = args.root / 'examples/rope/raw/Meta/real_obj_meta.json'
        metric_path = args.root / 'src/f2g_pose/metrics.py'
        if digest(meta_path) != config['object_meta_sha256']:
            raise ValueError('Object symmetry metadata differs from the original evaluation')
        if digest(metric_path) != old['source_sha256']['metrics.py']:
            raise ValueError('Official metrics source differs from the original evaluation')
        for name in ('numpy', 'scipy', 'cutoop'):
            if importlib.metadata.version(name) != config['environment']['packages'][name]:
                raise ValueError('Metric dependency version differs: ' + name)
        spec = importlib.util.spec_from_file_location('checked_f2g_metrics', metric_path)
        metrics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metrics)
        from cutoop.obj_meta import ObjectMetaData
        metadata = ObjectMetaData.load_json(str(meta_path))
        symmetries = []
        for row in rows:
            s = metadata.instance_dict[row['object_id']].tag.symmetry
            symmetries.append(dict(any=bool(s.any), x=s.x, y=s.y, z=s.z))
        keys = ('pred_affine', 'pred_size', 'gt_affine', 'gt_size', 'labels', 'iou', 'degrees', 'shift_cm')
        chunks = {k: [] for k in keys}
        for path in sorted((evaluation / 'parts').glob('*.npz')):
            with np.load(path, allow_pickle=False) as archive:
                for k in keys:
                    chunks[k].append(archive[k])
        arrays = {k: np.concatenate(v) for k, v in chunks.items()}
        validate_predictions(arrays, 186)
        print('Reproducing original per-object metrics first...', flush=True)
        reference = criterion_for_predictions(arrays, arrays, symmetries, metrics.compute_criterion)
        reproduction = check_reproduction(arrays, reference)
        write(output / 'baseline_reproduction.json', reproduction)
        if not all(v['passed'] for v in reproduction.values()):
            raise ValueError('Original metrics failed reproduction; candidates not evaluated')
        original = metrics.summarize(arrays['labels'], reference['iou'], reference['degrees'], reference['shift_cm'])
        auc_original = 100 * original['class_means']['iou_auc'][1]
        if not np.isclose(auc_original, 100 * saved_metrics['class_means']['iou_auc'][1], rtol=0, atol=1e-8):
            raise ValueError('Original AUC50 failed reproduction')
        summary['original_auc50_percent'] = auc_original
        for mode in args.modes:
            path = candidate / f'{mode}-capacity-8.npz'
            print(f'Evaluating {mode} (CPU metrics only)...', flush=True)
            with np.load(path, allow_pickle=False) as archive:
                prediction = {k: archive[k] for k in ('pred_affine', 'pred_size')}
            validate_predictions(prediction, 186)
            criterion = criterion_for_predictions(prediction, arrays, symmetries, metrics.compute_criterion)
            result = metrics.summarize(arrays['labels'], criterion['iou'], criterion['degrees'], criterion['shift_cm'])
            write(output / f'{mode}-metrics.json', result)
            np.savez_compressed(output / f'{mode}-criteria.npz', **criterion, labels=arrays['labels'])
            delta = {k: criterion[k] - reference[k] for k in reference}
            entry = decide(auc_original, 100 * result['class_means']['iou_auc'][1], evaluated=len(criterion['iou']), excluded=0)
            entry.update(prediction_sha256=digest(path), class_means=result['class_means'],
                         per_object_delta={k: dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
                                           for k, v in delta.items()})
            summary['candidates'][mode] = entry
            write(output / 'summary.json', summary)
            print(f"  {mode}: AUC50 {entry['candidate_auc50_percent']:.4f}% "
                  f"(drop {entry['drop_percentage_points']:+.4f} pp) -> {entry['decision']}", flush=True)
        summary['status'] = 'DECIDED'
    except Exception:
        summary.update(status='ERROR', error=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)


if __name__ == '__main__':
    main()
