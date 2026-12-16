"""Explain the capacity-4 IoU jump of flashlight object 80 with the official metric (CPU only).

Hypothesis: the object has 'any rotation about y' symmetry and the prediction is
almost upside down (~180 deg error). Symmetry calibration then picks a rotation
about y that is ill-conditioned, so a ~1e-7 prediction change can move the
calibrated box and its IoU. Tests: reproduce saved criteria, compare calibrated
rotations, scan the straight path between the two predictions, and perturb the
capacity-1 prediction by tiny random rotations. Object 12 is a control.
"""
from argparse import ArgumentParser
import contextlib
import io
import json
from pathlib import Path

import numpy as np


def payload(gt, pred_affine, pred_size, index, symmetry):
    return dict(gt_affine=gt['gt_affine'][index:index + 1].copy(), gt_size=gt['gt_size'][index:index + 1].copy(),
                gt_class_labels=gt['labels'][index:index + 1].copy(), gt_sym_labels=[dict(symmetry)],
                pred_affine=np.asarray(pred_affine, np.float32)[None].copy(),
                pred_size=np.asarray(pred_size, np.float32)[None].copy())


def calibrated(data):
    """Official calibration, returning (criterion, calibrated prediction rotation or None)."""
    from cutoop.eval_utils import DetectMatch
    from cutoop.rotation import SymLabel
    data = dict(data)
    data['gt_sym_labels'] = [SymLabel(**s) for s in data['gt_sym_labels']]
    with contextlib.redirect_stderr(io.StringIO()):
        dm = DetectMatch(**data).calibrate_rotation(silent=True)
        criterion = [float(np.asarray(v)[0]) for v in dm.criterion()]
    affine = getattr(dm, 'pred_affine', None)
    return criterion, None if affine is None else np.asarray(affine)[0, :3, :3].astype(np.float64)


def rotation_angle_deg(a, b):
    """Angle of a.T @ b via atan2(|skew|, cos): stable for tiny angles, unlike arccos of the trace."""
    r = a.T @ b
    sine = np.linalg.norm([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2
    cosine = (np.trace(r) - 1) / 2
    return float(np.degrees(np.arctan2(sine, cosine)))


def small_rotation(rng, scale):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.normal() * scale
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def analyse(index, gt, pred1, pred4, symmetry, saved, samples, scale, seed):
    report = dict(index=index, symmetry=symmetry)
    crit1, rot1 = calibrated(payload(gt, pred1['pred_affine'][index], pred1['pred_size'][index], index, symmetry))
    crit4, rot4 = calibrated(payload(gt, pred4['pred_affine'][index], pred4['pred_size'][index], index, symmetry))
    report['criterion'] = dict(capacity1=dict(zip(('iou', 'degrees', 'shift_cm'), crit1)),
                               capacity4=dict(zip(('iou', 'degrees', 'shift_cm'), crit4)))
    report['reproduces_saved'] = bool(np.isclose(crit1[0], saved['c1'][index], rtol=0, atol=1e-9)
                                      and np.isclose(crit4[0], saved['c4'][index], rtol=0, atol=1e-9))
    report['prediction_max_abs_change'] = dict(
        affine=float(np.abs(pred1['pred_affine'][index] - pred4['pred_affine'][index]).max()),
        size=float(np.abs(pred1['pred_size'][index] - pred4['pred_size'][index]).max()))
    raw1 = pred1['pred_affine'][index][:3, :3].astype(np.float64)
    raw4 = pred4['pred_affine'][index][:3, :3].astype(np.float64)
    gt_rot = gt['gt_affine'][index][:3, :3].astype(np.float64)
    report['raw_rotation_change_deg'] = rotation_angle_deg(raw1, raw4)
    report['angle_pred_y_vs_gt_y_deg'] = float(np.degrees(np.arccos(np.clip(raw1[:, 1] @ gt_rot[:, 1], -1, 1))))
    if rot1 is not None and rot4 is not None:
        report['calibrated_rotation_change_deg'] = rotation_angle_deg(rot1, rot4)
        report['amplification'] = report['calibrated_rotation_change_deg'] / max(report['raw_rotation_change_deg'], 1e-12)
    else:
        report['calibrated_rotation_change_deg'] = None
    # Straight path between the two saved predictions (both tiny; stays near-orthonormal).
    path = []
    for t in np.linspace(0, 1, 101):
        affine = (1 - t) * pred1['pred_affine'][index] + t * pred4['pred_affine'][index]
        size = (1 - t) * pred1['pred_size'][index] + t * pred4['pred_size'][index]
        path.append(calibrated(payload(gt, affine, size, index, symmetry))[0][0])
    steps = np.abs(np.diff(path))
    report['path_scan'] = dict(points=len(path), iou_min=float(min(path)), iou_max=float(max(path)),
                               largest_step=float(steps.max()), steps_over_1e3=int((steps > 1e-3).sum()), iou=path)
    # Tiny random rotations of the capacity-1 prediction.
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        affine = pred1['pred_affine'][index].astype(np.float64).copy()
        affine[:3, :3] = small_rotation(rng, scale) @ affine[:3, :3]
        values.append(calibrated(payload(gt, affine, pred1['pred_size'][index], index, symmetry))[0][0])
    values = np.array(values)
    report['perturbation'] = dict(samples=samples, rotation_scale_rad=scale, iou_min=float(values.min()),
                                  iou_max=float(values.max()), iou_std=float(values.std()),
                                  iou_range=float(values.max() - values.min()))
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--saved-accuracy', type=Path, required=True, help='batch-saved-accuracy run (step 5D)')
    parser.add_argument('--batch-run', type=Path, required=True, help='radio-batch-check run with both-capacity-*.npz')
    parser.add_argument('--baseline', type=Path, required=True, help='accuracy-original run (ground truth parts)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--indices', type=int, nargs='+', default=[80, 12])
    parser.add_argument('--samples', type=int, default=200)
    parser.add_argument('--scale', type=float, default=1e-6, help='Random rotation size (rad), ~the observed change')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    symmetries = json.loads((args.saved_accuracy / 'symmetries.json').read_text())
    parts = sorted((args.baseline / 'evaluation/parts').glob('*.npz'))
    chunks = {k: [] for k in ('gt_affine', 'gt_size', 'labels')}
    for path in parts:
        with np.load(path, allow_pickle=False) as archive:
            for key in chunks:
                chunks[key].append(archive[key])
    gt = {k: np.concatenate(v) for k, v in chunks.items()}
    load = lambda p: {k: v for k, v in np.load(p, allow_pickle=False).items()}
    pred1, pred4 = load(args.batch_run / 'both-capacity-1.npz'), load(args.batch_run / 'both-capacity-4.npz')
    saved = dict(c1=load(args.saved_accuracy / 'both-capacity-1-criteria.npz')['iou'],
                 c4=load(args.saved_accuracy / 'both-capacity-4-criteria.npz')['iou'])
    import cutoop
    result = dict(scope='CPU diagnostic of the official criterion; no inference, no new accuracy claim',
                  cutoop=getattr(cutoop, '__version__', 'unknown'), objects=[])
    for index in args.indices:
        print(f'Object {index}: analysing ({args.samples} perturbations, 101 path points)...', flush=True)
        report = analyse(index, gt, pred1, pred4, symmetries[index], saved, args.samples, args.scale, seed=index)
        result['objects'].append(report)
        print(json.dumps({k: v for k, v in report.items() if k != 'path_scan'} |
                         dict(path_scan={k: v for k, v in report['path_scan'].items() if k != 'iou'}), indent=1), flush=True)
    obj = result['objects'][0]
    sensitive = obj['path_scan']['steps_over_1e3'] > 0 or obj['perturbation']['iou_range'] > 1e-3
    result['conclusion'] = ('IoU of object %d is discontinuous under ~1e-6 rad changes: metric sensitivity, not an accuracy change'
                            % obj['index']) if sensitive else 'No discontinuity reproduced; hypothesis not supported'
    (args.output / 'iou_jump_diagnostic.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(result['conclusion'], flush=True)


if __name__ == '__main__':
    main()
