"""Validate the new batch RADIO engine on the fixed subset, without timing it."""
from argparse import ArgumentParser
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
from build_f2g_radio_batch import require_preflight
from build_f2g_radio_engine import check_runtime
from f2g_frame_batches import frame_batches, occupancy, strict_comparison
from f2g_radio_batch import checked_batch_build, batch_radio_context
from f2g_radio_trt import feature_check
from run_f2g_batch_preflight import validate_inputs, predict_batches, write, digest


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in ('pred_affine', 'pred_size')}


def check_preflight_identity(folder, current, records, items):
    old = json.loads((folder / 'provenance.json').read_text())
    for key in ('torch', 'cuda', 'gpu', 'tf32', 'manifest_sha256', 'checkpoint_sha256',
                'radio_checkpoint_sha256', 'source_sha256', 'radio_source_sha256'):
        if old[key] != current[key]:
            raise ValueError('Batch preflight identity differs: ' + key)
    if records != [json.loads(line) for line in (folder / 'sample_manifest.jsonl').read_text().splitlines()]:
        raise ValueError('Batch preflight object identity/order differs')
    fingerprint = hashlib.sha256()
    for item in items:
        for key in ('points', 'rgb', 'rows', 'columns', 'center'):
            array = np.ascontiguousarray(getattr(item['observation'], key))
            fingerprint.update(str((key, array.shape, array.dtype.str)).encode())
            fingerprint.update(array.tobytes())
    if fingerprint.hexdigest() != json.loads((folder / 'summary.json').read_text())['observations_sha256']:
        raise ValueError('Preprocessed observations differ from batch preflight')
    return fingerprint.hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'preflight', 'build-report', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', passes={}, features={}, failures=[], energy=None,
                   scope='Pose/size and RADIO feature validation; no timing, AUC or energy measurement')
    torch = None
    try:
        require_preflight(args.preflight)
        for name in (Path(__file__).name, 'f2g_radio_batch.py', 'build_f2g_radio_batch.py',
                     'run_f2g_batch_preflight.py', 'f2g_frame_batches.py', 'f2g_moe_batched.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        import tensorrt as trt
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        base = json.loads((args.combined_reference / 'radio_engine.json').read_text())['identity']
        engine, build = checked_batch_build(args.build_report, root, base)
        check_runtime(base, dict(torch=torch.__version__, cuda=torch.version.cuda,
                                 gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0))), trt.__version__)
        current.update(variant='radio_batch_validation', radio='TensorRT FP32 batch profile min/opt/max 1/4/6',
                       batch_engine=build, preflight=str(args.preflight),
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
        if estimator.config['image_size'] != base['image_size']:
            raise ValueError('Model crop size differs from the engine')
        dataset = PoseDataset(config['data_root'], records, seed=0, image_size=estimator.config['image_size'])
        items = [dataset[index] for index in range(len(records))]
        errors = [item for item in items if 'error' in item]
        if errors:
            write(output / 'invalid_objects.json', errors)
            raise ValueError('Invalid observations; no exclusions allowed')
        summary['observations_sha256'] = check_preflight_identity(args.preflight, current, records, items)
        plans = {b: frame_batches(records, b) for b in current['capacities']}
        write(output / 'batch_plan.json', {b: dict(**occupancy(records, b), manifest_indices=plan) for b, plan in plans.items()})
        radio = estimator.model.base_model.radio_encoder
        # One real same-frame batch for each executed size, with a separate
        # per-object feature check so a bad sample cannot hide in a batch average.
        selected = {}
        for plan in plans.values():
            for indices in plan:
                selected.setdefault(len(indices), indices)
        captures = {}
        print('Capturing PyTorch RADIO features for actual batches 1, 2, 4, 6...', flush=True)
        with torch.inference_mode():
            for count, indices in sorted(selected.items()):
                x = np.stack([items[i]['observation'].rgb for i in indices])
                features = radio.forward_intermediates(torch.from_numpy(x).to(estimator.device),
                                                      indices=[8, 16, 23], intermediates_only=True)
                captures[count] = dict(x=x, features=[v.detach().cpu().numpy() for v in features], indices=indices)
                del features
        modules = [(name, module) for name, module in estimator.model.base_model.encoder.named_modules()
                   if isinstance(module, MoeMlp)]
        if len(modules) != 8:
            raise ValueError('Expected eight MoE blocks')
        counts = dict.fromkeys((name for name, _ in modules), 0)
        handles = []
        def counter(name):
            def hook(_module, _inputs):
                counts[name] += 1
            return hook
        for name, module in modules:
            handles.append(module.register_forward_pre_hook(counter(name)))
        results = {}
        try:
            with batch_radio_context(radio, engine, estimator.device, base['image_size'], torch) as runner:
                with torch.inference_mode():
                    for count, capture in captures.items():
                        actual = runner.forward_intermediates(torch.from_numpy(capture['x']).to(estimator.device),
                                                              indices=[8, 16, 23], intermediates_only=True)
                        actual = [v.detach().cpu().numpy() for v in actual]
                        checks = [feature_check([v[i:i+1] for v in capture['features']],
                                                [v[i:i+1] for v in actual], .999, .01) for i in range(count)]
                        summary['features'][str(count)] = dict(manifest_indices=capture['indices'], objects=checks,
                                                               passed=all(v['passed'] for v in checks))
                        print(f'RADIO batch {count} features: ' + ('PASS' if all(v['passed'] for v in checks) else 'REVIEW'), flush=True)
                        np.savez_compressed(output / f'features-batch-{count}.npz', rgb=capture['x'],
                                            **{f'reference_{i}': v for i, v in enumerate(capture['features'])},
                                            **{f'actual_{i}': v for i, v in enumerate(actual)})
                        if not all(v['passed'] for v in checks):
                            summary['failures'].append(f'features-batch-{count}')
                write(output / 'summary.json', summary)
                if summary['failures']:
                    raise AssertionError('Batch RADIO feature check failed; raw features saved')
                for variant in ('radio', 'both'):
                    with BatchedMoeContext(modules) if variant == 'both' else nullcontext() as adapter:
                        if adapter is not None:
                            summary['packed_bytes'] = adapter.packed_bytes
                        for capacity, plan in plans.items():
                            label = f'{variant}-capacity-{capacity}'
                            summary['active_pass'] = label
                            write(output / 'summary.json', summary)
                            print(f'{label}: validating 186 objects, {len(plan)} calls...', flush=True)
                            before, radio_before = dict(counts), runner.calls
                            torch.cuda.reset_peak_memory_stats(estimator.device)
                            predictions = predict_batches(estimator, items, plan, torch)
                            results[label] = predictions
                            np.savez_compressed(output / (label + '.npz'), **predictions)
                            reference_variant = 'original' if variant == 'radio' else 'moe'
                            report = dict(**occupancy(records, capacity), radio_calls=runner.calls-radio_before,
                                          module_calls={name: counts[name]-before[name] for name in counts},
                                          peak_allocated_MiB=torch.cuda.max_memory_allocated(estimator.device)/2**20,
                                          memory_scope='Torch only; excludes TensorRT and is not a warmed performance run')
                            report['vs_pytorch_same_capacity'] = strict_comparison(
                                load_arrays(args.preflight / f'{reference_variant}-capacity-{capacity}.npz'), predictions)
                            report['vs_original_batch1'] = strict_comparison(
                                load_arrays(args.preflight / 'original-capacity-1.npz'), predictions)
                            report['vs_own_batch1'] = strict_comparison(results[f'{variant}-capacity-1'], predictions)
                            if variant == 'both':
                                report['moe_vs_radio_same_capacity'] = strict_comparison(results[f'radio-capacity-{capacity}'], predictions)
                            report['passed'] = all(v['passed'] for v in report.values() if isinstance(v, dict) and 'passed' in v)
                            if report['radio_calls'] != len(plan) or any(v != len(plan) for v in report['module_calls'].values()):
                                raise RuntimeError('Adapter call audit differs from planned batch count')
                            summary['passes'][label] = report
                            if not report['passed']:
                                summary['failures'].append(label)
                            write(output / 'summary.json', summary)
                            print(label + ': ' + ('PASS' if report['passed'] else 'REVIEW; predictions saved'), flush=True)
                summary['radio_audit'] = dict(calls=runner.calls, input_shapes=runner.input_shapes)
        finally:
            for handle in handles:
                handle.remove()
        summary['status'] = 'PASS' if not summary['failures'] else 'REVIEW'
        summary.pop('active_pass', None)
        if summary['failures']:
            raise AssertionError('Strict pose/size checks failed; inspect predictions before timing')
        print('Batch TensorRT validation PASS. Performance ablation and final accuracy evaluation remain separate.', flush=True)
    except Exception as exc:
        summary.update(status='OOM' if torch is not None and isinstance(exc, torch.OutOfMemoryError) else 'REVIEW',
                       error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)


if __name__ == '__main__':
    main()
