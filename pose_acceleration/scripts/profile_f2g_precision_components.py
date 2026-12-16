"""I13: where does GPU time go in the batched final configuration, per RADIO precision?

Whole-frame batching + batched MoE, sequential calls (no prefetch), 37 frames x sweeps.
Component CUDA events (same partition as the original component profile) around each
frame's model call; per-object values divide by the actual batch size. Before profiling,
each engine must reproduce its saved predictions exactly. Diagnostic: CUDA events include
stream gaps; not an end-to-end latency measurement.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import shutil
import statistics
import traceback

import numpy as np
from check_f2g_radio_batch import check_preflight_identity, load_arrays
from f2g_frame_batches import frame_batches, strict_comparison
from f2g_radio_batch import batch_radio_context
from profile_f2g_original import ComponentRanges, install_ranges, COMPONENTS
from run_f2g_batch_preflight import validate_inputs, predict_batches, write, digest

KEYS = ('points', 'rgb', 'rows', 'columns')
CAPACITY = 8


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'preflight', 'batch-check', 'precision-run', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--engines', nargs='+', default=['fp32', 'tf32', 'fp16', 'mixed'],
                        choices=['fp32', 'tf32', 'fp16', 'mixed'])
    parser.add_argument('--sweeps', type=int, default=2)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', engines={}, scope='Diagnostic component CUDA events, batched final configuration, no prefetch')
    rows, torch = [], None
    try:
        for name in (Path(__file__).name, 'f2g_radio_precision.py', 'f2g_radio_batch.py', 'profile_f2g_original.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        base = json.loads((args.combined_reference / 'radio_engine.json').read_text())['identity']
        engines, references = {}, {}
        if 'fp32' in args.engines:
            from f2g_radio_batch import checked_batch_build
            engines['fp32'], _ = checked_batch_build(args.batch_check / 'build' / 'build_status.json', root, base)
            references['fp32'] = args.batch_check / f'both-capacity-{CAPACITY}.npz'
        from f2g_radio_precision import checked_precision_engine
        for mode in [m for m in args.engines if m != 'fp32']:
            engines[mode], _ = checked_precision_engine(args.precision_run / 'builds' / f'build-{mode}' / 'build_status.json')
            references[mode] = args.precision_run / 'predict' / f'{mode}-capacity-{CAPACITY}.npz'
        current.update(variant='i13_precision_component_profile', engines={k: str(v) for k, v in engines.items()},
                       scripts_sha256={p.name: digest(p) for p in output.glob('*.py')})
        write(output / 'provenance.json', current)
        config = current['arguments']
        from f2g_pose.estimator import PoseEstimator
        from f2g_pose.data import PoseDataset
        from f2g_pose.transformer import MoeMlp
        from f2g_moe_batched import BatchedMoeContext
        print('Loading F2G and preparing the 186 observations (untimed)...', flush=True)
        estimator = PoseEstimator(config['checkpoint'], radio_repository=config['radio_repository'],
                                  radio_checkpoint=config['radio_checkpoint'], device='cuda:0', seed=0)
        image_size = estimator.config['image_size']
        dataset = PoseDataset(config['data_root'], records, seed=0, image_size=image_size)
        items = [dataset[i] for i in range(len(records))]
        if any('error' in item for item in items):
            raise ValueError('Invalid observations')
        check_preflight_identity(args.preflight, current, records, items)
        plan = frame_batches(records, CAPACITY)
        radio = estimator.model.base_model.radio_encoder
        modules = [(n, m) for n, m in estimator.model.base_model.encoder.named_modules() if isinstance(m, MoeMlp)]
        for mode, engine in engines.items():
            print(f'{mode}: reproduction check, warmup, then {args.sweeps} profiled sweeps...', flush=True)
            with batch_radio_context(radio, engine, estimator.device, image_size, torch):
                with BatchedMoeContext(modules):
                    predictions = predict_batches(estimator, items, plan, torch)  # also the warmup sweep
                    check = strict_comparison(load_arrays(references[mode]), predictions)
                    if not check['passed']:
                        raise AssertionError(f'{mode} does not reproduce {references[mode].name}')
                    per_object = {c: [] for c in (*COMPONENTS, 'model', 'upload')}
                    class Uploader:  # batched upload, timed under the profiler's required 'upload' label
                        def upload(self, observations):
                            return [torch.from_numpy(np.stack([getattr(o, k) for o in observations])).to(estimator.device)
                                    for k in KEYS]
                    uploader = Uploader()
                    with ComponentRanges(torch) as ranges, torch.inference_mode():
                        install_ranges(ranges, estimator)
                        ranges.wrap(uploader, 'upload', 'upload')
                        for sweep in range(args.sweeps):
                            for indices in plan:
                                ranges.begin()
                                tensors = uploader.upload([items[i]['observation'] for i in indices])
                                estimator.model(*tensors, return_shape=False)
                                torch.cuda.synchronize(estimator.device)
                                gpu = ranges.collect()
                                row = dict(engine=mode, sweep=sweep, batch=len(indices),
                                           **{c: gpu[c] for c in (*COMPONENTS, 'model', 'upload')})
                                rows.append(row)
                                for c in per_object:
                                    per_object[c].append(gpu[c] / len(indices))
            frames = [r for r in rows if r['engine'] == mode]
            summary['engines'][mode] = dict(
                reproduction=check['passed'], calls=len(frames),
                per_object_ms={c: statistics.mean(v) for c, v in per_object.items()},
                per_frame_ms={c: statistics.mean(r[c] for r in frames) for c in (*COMPONENTS, 'model', 'upload')},
                radio_share_of_model=statistics.mean(r['radio'] for r in frames) / statistics.mean(r['model'] for r in frames))
            write(output / 'summary.json', summary)
            s = summary['engines'][mode]
            print(f"{mode}: model {s['per_frame_ms']['model']:.1f} ms/frame, RADIO {s['per_frame_ms']['radio']:.1f} "
                  f"({100 * s['radio_share_of_model']:.0f}%), rest {s['per_frame_ms']['model'] - s['per_frame_ms']['radio']:.1f}", flush=True)
        lines = ['Component CUDA time per frame (ms), whole-frame batching + batched MoE, no prefetch', '',
                 f"{'component':22}" + ''.join(f'{m:>9}' for m in engines)]
        for c in (*COMPONENTS, 'model', 'upload'):
            lines.append(f'{c:22}' + ''.join(f"{summary['engines'][m]['per_frame_ms'][c]:9.1f}" for m in engines))
        lines.append(f"{'RADIO share':22}" + ''.join(f"{100 * summary['engines'][m]['radio_share_of_model']:8.0f}%" for m in engines))
        (output / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        print('\n'.join(lines), flush=True)
        summary['status'] = 'COMPLETE'
    except Exception as exc:
        summary.update(status='OOM' if torch is not None and isinstance(exc, torch.OutOfMemoryError) else 'FAILED',
                       error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)
        if rows:
            with (output / 'frames.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    main()
