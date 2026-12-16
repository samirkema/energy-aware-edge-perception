"""Trace failed batch-engine objects across PyTorch, old TRT and new TRT."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import traceback
import numpy as np

from f2g_batch_diagnostics import capture_stages, compare_traces, pose_differences
from f2g_frame_batches import frame_batches, strict_comparison
from run_f2g_batch_preflight import validate_inputs, predict_batches, write, digest
from check_f2g_radio_batch import load_arrays, check_preflight_identity


def failed_indices(summary):
    found = set()
    for row in summary['passes'].values():
        for check in row.values():
            if isinstance(check, dict) and 'fields' in check:
                for field in check['fields'].values():
                    found.update(field.get('failed_object_indices', []))
    if not found:
        raise ValueError('No failed object indices in the saved run')
    return sorted(found)


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'radio-reference', 'preflight', 'failed-run', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', cases={}, comparisons={},
                   scope='Instrumented failure diagnosis only; no acceptance, accuracy, latency or energy claim')
    try:
        failure = json.loads((args.failed_run / 'summary.json').read_text())
        targets = failed_indices(failure)
        if len(targets) > 8:
            raise ValueError('More than eight failing objects; inspect scope before a targeted trace')
        for name in (Path(__file__).name, 'f2g_batch_diagnostics.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        from f2g_accuracy_radio import checked_engine
        from f2g_radio_batch import checked_batch_build, batch_radio_context
        from f2g_radio_trt import radio_context
        from f2g_moe_batched import BatchedMoeContext
        from f2g_pose.estimator import PoseEstimator
        from f2g_pose.data import PoseDataset
        from f2g_pose.transformer import MoeMlp
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        old_engine, old_info = checked_engine(args.radio_reference.resolve(), root, current, torch)
        new_engine, build = checked_batch_build(args.failed_run / 'build/build_status.json', root, old_info['identity'])
        # Tie this diagnostic to the precise saved candidate, not an unrelated failure.
        old_provenance = json.loads((args.failed_run / 'provenance.json').read_text())
        if old_provenance['batch_engine'] != build:
            raise ValueError('Failed run used a different engine build')
        for key in ('manifest_sha256', 'source_sha256', 'checkpoint_sha256', 'radio_checkpoint_sha256'):
            if old_provenance[key] != current[key]:
                raise ValueError('Failed run identity differs: ' + key)
        current.update(variant='batch_failure_trace', failed_run=str(args.failed_run), targets=targets,
                       radio='Diagnostic variants: PyTorch, accepted TRT batch 1, candidate TRT batches 1-6',
                       old_engine=old_info, new_engine=build,
                       diagnostic_scripts={name: digest(Path(__file__).with_name(name))
                                           for name in (Path(__file__).name, 'f2g_batch_diagnostics.py')})
        write(output / 'provenance.json', current)
        config = current['arguments']
        print('Reusing both engines; no rebuild. Target manifest indices:', targets, flush=True)
        estimator = PoseEstimator(config['checkpoint'], radio_repository=config['radio_repository'],
                                  radio_checkpoint=config['radio_checkpoint'], device='cuda:0', seed=0)
        dataset = PoseDataset(config['data_root'], records, seed=0, image_size=estimator.config['image_size'])
        items = [dataset[i] for i in range(len(records))]
        if any('error' in item for item in items):
            raise ValueError('Invalid observation; no silent exclusions')
        summary['observations_sha256'] = check_preflight_identity(args.preflight, current, records, items)
        cases = {}
        for target in targets:
            for capacity in (1, 2):
                indices = next(chunk for chunk in frame_batches(records, capacity) if target in chunk)
                cases[f'object-{target}-capacity-{capacity}'] = dict(target=target, capacity=capacity,
                    indices=indices, target_position=indices.index(target), record=records[target])
        summary['case_definitions'] = cases
        combined_parts = {key: [] for key in ('pred_affine', 'pred_size')}
        for path in sorted((args.combined_reference / 'evaluation/parts').glob('*.npz')):
            with np.load(path, allow_pickle=False) as part:
                for key in combined_parts:
                    combined_parts[key].append(part[key])
        combined_saved = {key: np.concatenate(values) for key, values in combined_parts.items()}
        if any(len(value) != len(records) for value in combined_saved.values()):
            raise ValueError('Combined reference object count differs')
        modules = [(name, module) for name, module in estimator.model.base_model.encoder.named_modules()
                   if isinstance(module, MoeMlp)]
        if len(modules) != 8:
            raise ValueError('Expected eight MoE blocks')
        radio = estimator.model.base_model.radio_encoder
        stage_paths, plain_results = {}, {}
        for variant in ('original', 'moe', 'old_radio', 'old_both', 'new_radio', 'new_both'):
            with ExitStack() as stack:
                if variant.startswith('old_'):
                    stack.enter_context(radio_context(radio, old_engine, estimator.device, estimator.config['image_size'], torch))
                elif variant.startswith('new_'):
                    stack.enter_context(batch_radio_context(radio, new_engine, estimator.device, estimator.config['image_size'], torch))
                if variant in ('moe', 'old_both', 'new_both'):
                    stack.enter_context(BatchedMoeContext(modules))
                for key, case in cases.items():
                    if variant.startswith('old_') and case['capacity'] != 1:
                        continue
                    selected = [items[i] for i in case['indices']]
                    position = case['target_position']
                    plan = [list(range(len(selected)))]
                    def focus(arrays): return {k: v[position:position+1] for k, v in arrays.items()}
                    label = variant + '-' + key
                    print('Tracing', label, flush=True)
                    first = focus(predict_batches(estimator, selected, plan, torch))
                    second = focus(predict_batches(estimator, selected, plan, torch))
                    with capture_stages(estimator.model, modules, position, len(selected), torch) as stages:
                        traced = focus(predict_batches(estimator, selected, plan, torch))
                    np.savez_compressed(output / (label + '-stages.npz'), **stages)
                    stage_paths[(variant, key)] = output / (label + '-stages.npz')
                    np.savez_compressed(output / (label + '-predictions.npz'),
                                        **{f'{prefix}_{k}': v for prefix, value in (('plain', first), ('repeat', second), ('traced', traced)) for k, v in value.items()})
                    plain_results[(variant, key)] = first
                    row = dict(repeat_check=strict_comparison(first, second), hook_check=strict_comparison(first, traced))
                    if variant in ('original', 'moe'):
                        saved = load_arrays(args.preflight / f'{variant}-capacity-{case["capacity"]}.npz')
                    elif variant.startswith('new_'):
                        saved = load_arrays(args.failed_run / f'{variant.removeprefix("new_")}-capacity-{case["capacity"]}.npz')
                    elif variant == 'old_both':
                        saved = combined_saved
                    else:
                        saved = None
                    if saved is not None:
                        saved = {k: v[case['target']:case['target']+1] for k, v in saved.items()}
                        row['saved_run_reproduction'] = strict_comparison(saved, first)
                    summary['cases'][label] = row
                    write(output / 'summary.json', summary)
        for key, case in cases.items():
            pairs = [('original', 'moe'), ('original', 'new_radio'), ('new_radio', 'new_both')]
            if case['capacity'] == 1:
                pairs += [('original', 'old_radio'), ('old_radio', 'new_radio'), ('old_radio', 'old_both')]
            for ref, actual in pairs:
                with np.load(stage_paths[(ref, key)]) as a, np.load(stage_paths[(actual, key)]) as b:
                    report = compare_traces({k: a[k] for k in a.files}, {k: b[k] for k in b.files})
                report['pose_differences'] = pose_differences(plain_results[(ref, key)], plain_results[(actual, key)])
                report['strict_pose_size'] = strict_comparison(plain_results[(ref, key)], plain_results[(actual, key)])
                summary['comparisons'][f'{key}/{actual}_vs_{ref}'] = report
        summary['status'] = 'DIAGNOSTICS_COMPLETE_NOT_ACCEPTANCE'
        print('Trace saved. Original REVIEW remains; inspect routing/stages and hook/repeat checks before changing code.', flush=True)
    except Exception as exc:
        summary.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)


if __name__ == '__main__':
    main()
