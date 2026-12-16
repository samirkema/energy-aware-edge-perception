"""O1: predict all 186 objects with each reduced-precision RADIO engine (final configuration:
whole-frame batching + batched MoE). Features and differences from FP32 are diagnostics only;
the accept/reject decision is the AUC50 margin, evaluated afterwards on CPU."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
from check_f2g_radio_batch import check_preflight_identity, load_arrays
from f2g_frame_batches import frame_batches, occupancy, strict_comparison
from f2g_radio_batch import batch_radio_context
from f2g_radio_precision import MODES, checked_precision_engine
from f2g_radio_trt import feature_check
from run_f2g_batch_preflight import validate_inputs, predict_batches, write, digest

CAPACITY = 8  # whole frame: actual batches of 4 or 6 objects


def rotation_difference_deg(a, b):
    r = np.einsum('nji,njk->nik', a[:, :3, :3].astype(np.float64), b[:, :3, :3].astype(np.float64))
    cos = np.clip((np.trace(r, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cos))


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'preflight', 'batch-check', 'builds', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', modes={}, energy=None,
                   scope='Predictions for the AUC50 decision; feature/prediction differences are diagnostics, not gates')
    torch = None
    try:
        for name in (Path(__file__).name, 'f2g_radio_precision.py', 'f2g_radio_batch.py', 'run_f2g_batch_preflight.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False  # TF32 only inside the TF32 engine, never in PyTorch
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        engines = {m: checked_precision_engine(args.builds / f'build-{m}' / 'build_status.json') for m in args.modes}
        current.update(variant='o1_radio_precision_predictions', capacity=CAPACITY, modes=args.modes,
                       engines={m: dict(engine=str(e), engine_sha256=r['engine_sha256'], identity=r['identity'])
                                for m, (e, r) in engines.items()},
                       scripts_sha256={p.name: digest(p) for p in output.glob('*.py')})
        write(output / 'provenance.json', current)
        config = current['arguments']
        from f2g_pose.estimator import PoseEstimator
        from f2g_pose.data import PoseDataset
        from f2g_pose.transformer import MoeMlp
        from f2g_moe_batched import BatchedMoeContext
        print('Loading F2G and preparing the same 186 observations...', flush=True)
        estimator = PoseEstimator(config['checkpoint'], radio_repository=config['radio_repository'],
                                  radio_checkpoint=config['radio_checkpoint'], device='cuda:0', seed=0)
        image_size = estimator.config['image_size']
        dataset = PoseDataset(config['data_root'], records, seed=0, image_size=image_size)
        items = [dataset[i] for i in range(len(records))]
        if any('error' in item for item in items):
            raise ValueError('Invalid observations; no exclusions allowed')
        summary['observations_sha256'] = check_preflight_identity(args.preflight, current, records, items)
        plan = frame_batches(records, CAPACITY)
        summary['occupancy'] = occupancy(records, CAPACITY)
        radio = estimator.model.base_model.radio_encoder
        modules = [(n, m) for n, m in estimator.model.base_model.encoder.named_modules() if isinstance(m, MoeMlp)]
        if len(modules) != 8:
            raise ValueError('Expected eight MoE blocks')
        # PyTorch FP32 reference features for one 6-object frame (diagnostic).
        sample = next(b for b in plan if len(b) == 6)
        x = np.stack([items[i]['observation'].rgb for i in sample])
        with torch.inference_mode():
            ref = [v.detach().cpu().numpy() for v in radio.forward_intermediates(
                torch.from_numpy(x).to(estimator.device), indices=[8, 16, 23], intermediates_only=True)]
        fp32 = load_arrays(args.batch_check / f'both-capacity-{CAPACITY}.npz')
        for mode, (engine, _) in engines.items():
            print(f'{mode}: predicting 186 objects in {len(plan)} whole-frame batches...', flush=True)
            with batch_radio_context(radio, engine, estimator.device, image_size, torch) as runner:
                with torch.inference_mode():
                    out = [v.detach().cpu().numpy() for v in runner.forward_intermediates(
                        torch.from_numpy(x).to(estimator.device), indices=[8, 16, 23], intermediates_only=True)]
                features = [feature_check([v[i:i + 1] for v in ref], [v[i:i + 1] for v in out], .999, .01)
                            for i in range(len(sample))]
                with BatchedMoeContext(modules):
                    predictions = predict_batches(estimator, items, plan, torch)
            np.savez_compressed(output / f'{mode}-capacity-{CAPACITY}.npz', **predictions)
            rot = rotation_difference_deg(fp32['pred_affine'], predictions['pred_affine'])
            trans_mm = np.linalg.norm(fp32['pred_affine'][:, :3, 3] - predictions['pred_affine'][:, :3, 3], axis=1) * 1e3
            summary['modes'][mode] = dict(
                feature_diagnostic=dict(objects=len(features),
                                        min_cosine=min((v['cosine'] for f in features for v in f['layers'].values()
                                                        if 'cosine' in v), default=None),
                                        max_relative_l2=max((v['relative_l2'] for f in features for v in f['layers'].values()
                                                             if 'relative_l2' in v), default=None),
                                        checks=features),
                vs_fp32_batch_engine=dict(strict=strict_comparison(fp32, predictions)['passed'],
                                          rotation_deg_max=float(rot.max()), rotation_deg_mean=float(rot.mean()),
                                          translation_mm_max=float(trans_mm.max()),
                                          size_mm_max=float(np.abs(fp32['pred_size'] - predictions['pred_size']).max() * 1e3)))
            write(output / 'summary.json', summary)
            print(f"{mode}: max rotation diff vs FP32 {rot.max():.4f} deg, mean {rot.mean():.4f} deg", flush=True)
        summary['status'] = 'PREDICTIONS_SAVED_AUC_PENDING'
    except Exception as exc:
        summary.update(status='OOM' if torch is not None and isinstance(exc, torch.OutOfMemoryError) else 'FAILED',
                       error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)


if __name__ == '__main__':
    main()
