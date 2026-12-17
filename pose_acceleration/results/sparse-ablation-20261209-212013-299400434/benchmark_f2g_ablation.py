"""A3 cumulative ablation: all conditions in one session, Latin-square rounds.

C0 original -> C1 +TensorRT RADIO -> C2 +batched MoE -> C3 +whole-frame batching
-> C4 +CPU prefetch (depth 2); C5 prefetch depth 1; C6 MoE only (auxiliary).
Every condition must strictly reproduce saved validated predictions BEFORE any
timing starts. Same 37 frames / 186 objects, inputs in RAM, pose/size only,
FP32/TF32 off. No energy measurement.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import shutil
import statistics
import time
import traceback

import numpy as np
import benchmark_f2g_prefetch as prefetch
from benchmark_f2g_frame_batching import preload, frame_chunks, observation_hash, raw_clock
from f2g_ablation import conditions, reference_name, strict_reference, latin_order, summarize, summary_lines
from f2g_frame_batches import decode_arrays, strict_comparison
from f2g_pipeline_perf import run_stream, frame_row, clock_agreement
from run_f2g_batch_preflight import validate_inputs, write, digest

KEYS = ('points', 'rgb', 'rows', 'columns')


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'radio-reference', 'preflight',
                 'batch-check', 'build-report', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--conditions', nargs='+', help='Subset of C0..C9 (C0 required); default C0..C6')
    parser.add_argument('--rounds', type=int, help='Default: number of conditions (full Latin square)')
    parser.add_argument('--sweeps', type=int, default=2)
    parser.add_argument('--warmup-sweeps', type=int, default=1)
    parser.add_argument('--worker-timeout', type=float, default=300.0)
    parser.add_argument('--precision-run', type=Path, help='O1 radio-precision run (needed for C7-C9)')
    args = parser.parse_args()
    table = conditions(args.conditions)
    ids = [c['id'] for c in table]
    by_id = {c['id']: c for c in table}
    rounds = args.rounds or len(table)
    if min(rounds, args.sweeps, args.warmup_sweeps) < 1:
        parser.error('rounds, sweeps and warmup-sweeps must be >= 1')
    root, output = args.root.resolve(), args.output.resolve()
    preflight, batch_check = args.preflight.resolve(), args.batch_check.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', energy=None, issues=[],
                   scope='A3 cumulative ablation; pose/size only; Torch memory excludes TensorRT; no energy')
    torch = None
    passes, frame_rows, correctness = [], [], {}
    try:
        for name in (Path(__file__).name, 'f2g_ablation.py', 'benchmark_f2g_prefetch.py', 'f2g_pipeline_perf.py',
                     'benchmark_f2g_frame_batching.py', 'f2g_batch_perf.py', 'f2g_frame_batches.py', 'f2g_moe_batched.py', 'f2g_moe_sparse.py',
                     'f2g_radio_batch.py', 'f2g_radio_trt.py', 'run_f2g_batch_preflight.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        import tensorrt as trt
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        expected_hash = json.loads((preflight / 'summary.json').read_text())['observations_sha256']
        base = json.loads((args.combined_reference / 'radio_engine.json').read_text())['identity']
        from build_f2g_radio_engine import check_runtime
        check_runtime(base, dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                                 capability=list(torch.cuda.get_device_capability(0))), trt.__version__)
        engines = {}
        if any(c['radio'] == 'trt-batch' for c in table):
            from f2g_radio_batch import checked_batch_build
            engines['trt-batch'], current['batch_engine'] = checked_batch_build(args.build_report, root, base)
        precision_modes = [c['radio'][5:] for c in table if c['radio'].startswith('prec-')]
        if precision_modes:
            if args.precision_run is None:
                raise ValueError('C7-C9 need --precision-run (the O1 radio-precision run)')
            from f2g_radio_precision import checked_precision_engine
            decisions = json.loads((args.precision_run / 'accuracy' / 'summary.json').read_text())
            current['precision_engines'] = {}
            for mode in precision_modes:
                if decisions['candidates'].get(mode, {}).get('decision') != 'ACCEPT':
                    raise ValueError(f'{mode} engine was not accepted by the AUC50 rule')
                engine, report = checked_precision_engine(args.precision_run / 'builds' / f'build-{mode}' / 'build_status.json')
                engines['prec-' + mode] = engine
                current['precision_engines'][mode] = dict(engine=str(engine), engine_sha256=report['engine_sha256'],
                                                          auc50_decision=decisions['candidates'][mode])
        if any(c['radio'] == 'trt-b1' for c in table):
            from f2g_accuracy_radio import checked_engine
            engines['trt-b1'], current['batch1_engine'] = checked_engine(args.radio_reference.resolve(), root, current, torch)
        cpus = dict(cpu_count=os.cpu_count(), affinity=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                    torch_threads=torch.get_num_threads())
        current.update(variant='a3_cumulative_ablation', conditions=table, rounds=rounds, sweeps=args.sweeps,
                       warmup_sweeps=args.warmup_sweeps, schedule='cyclic Latin square', cpus=cpus,
                       return_shape=False, energy=None,
                       numerical_status='C3-C5 use the batch engine: strict REVIEW on objects 12/137 vs PyTorch, '
                                        'no AUC50 decrease (step 31); gates here require reproducing its own saved predictions',
                       timing_scope='Frame latency = its CPU prep start to decoded poses (includes queue wait); '
                                    'throughput = objects / stream wall time; inputs preloaded; setup excluded',
                       scripts_sha256={p.name: digest(p) for p in output.glob('*.py')})
        write(output / 'provenance.json', current)
        config = current['arguments']

        from f2g_pose.estimator import PoseEstimator
        from f2g_pose.data import load_frame
        from f2g_pose.preprocess import prepare
        from f2g_pose.geometry import compute_rotation_matrix_from_ortho6d
        from f2g_pose.transformer import MoeMlp
        from f2g_moe_batched import BatchedMoeContext
        from f2g_radio_trt import radio_context
        from f2g_radio_batch import batch_radio_context
        print(f'CPUs: {cpus}. Loading F2G and preloading 37 frames (untimed)...', flush=True)
        estimator = PoseEstimator(config['checkpoint'], radio_repository=config['radio_repository'],
                                  radio_checkpoint=config['radio_checkpoint'], device='cuda:0', seed=0)
        image_size = estimator.config['image_size']
        if image_size != base['image_size']:
            raise ValueError('Model crop size differs from the engines')
        prefetch._STATE.update(inputs=preload(config['data_root'], records, image_size, load_frame), prepare=prepare)
        radio = estimator.model.base_model.radio_encoder
        modules = [(n, m) for n, m in estimator.model.base_model.encoder.named_modules() if isinstance(m, MoeMlp)]
        if len(modules) != 8:
            raise ValueError('Expected eight MoE blocks')
        plans = {c['capacity']: frame_chunks(records, c['capacity']) for c in table}
        target = {}
        bf16 = {'enabled': False}  # C12: same autocast scope as upstream evaluate.py (model call only)

        def run_gpu(indices, chunks, observations):
            obs, completion, device = dict(zip(indices, observations)), {}, estimator.device
            with torch.inference_mode():
                for chunk in chunks:
                    selected = [obs[i] for i in chunk]
                    tensors = [torch.from_numpy(np.stack([getattr(o, k) for o in selected])).to(device) for k in KEYS]
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16['enabled']):
                        ret = estimator.model(*tensors, return_shape=False)
                    decoded = decode_arrays(compute_rotation_matrix_from_ortho6d(ret[2].float()).cpu().numpy(),
                                            ret[3].float().cpu().numpy(), ret[4].float().cpu().numpy(),
                                            np.stack([o.center for o in selected]))
                    done = time.perf_counter()
                    for position, i in enumerate(chunk):
                        completion[i] = done
                        if target:
                            for key in ('pred_affine', 'pred_size'):
                                target[key][i] = decoded[key][position]
                    del tensors, ret
            return completion

        def contexts(c):
            # Engine load, RADIO offload, weight packing and worker start happen here, outside timing.
            stack, executor = ExitStack(), None
            try:
                if c['radio'] == 'trt-batch':
                    stack.enter_context(batch_radio_context(radio, engines['trt-batch'], estimator.device, image_size, torch))
                elif c['radio'].startswith('prec-'):
                    stack.enter_context(batch_radio_context(radio, engines[c['radio']], estimator.device, image_size, torch))
                elif c['radio'] == 'trt-b1':
                    stack.enter_context(radio_context(radio, engines['trt-b1'], estimator.device, image_size, torch))
                if c['radio'] == 'pytorch-bf16':
                    bf16['enabled'] = True
                    stack.callback(bf16.update, enabled=False)
                if c['moe'] == 'batched':
                    stack.enter_context(BatchedMoeContext(modules))
                elif c['moe'] == 'sparse':
                    from f2g_moe_sparse import SparseMoeContext
                    stack.enter_context(SparseMoeContext(modules))
                if c['pipeline'] != 'sequential':
                    executor = stack.enter_context(prefetch.make_executor('thread', 1))
                    if '+obj-' in c['pipeline']:  # I14: parallel object preparation inside the prefetch worker
                        kind, workers = c['pipeline'].split('+obj-')[1].split('-')
                        pool = stack.enter_context(prefetch.make_executor(kind, int(workers)))
                        prefetch._STATE['object_pool'] = pool
                        stack.callback(prefetch._STATE.pop, 'object_pool', None)
            except BaseException:
                stack.close()
                raise
            return stack, executor

        def stream(c, frames, executor, keep=False):
            return run_stream(frames, prefetch.prepare_frame, run_gpu, executor=executor, depth=max(c['depth'], 1),
                              timeout=args.worker_timeout, keep_observations=keep)

        # Validation phase: every condition must pass before any timing starts.
        for c in table:
            print(f"Validating {c['id']}: {c['label']}", flush=True)
            stack, executor = contexts(c)
            with stack:
                target.update(pred_affine=np.empty((len(records), 4, 4), np.float32),
                              pred_size=np.empty((len(records), 3), np.float32))
                try:
                    recs, _, _ = stream(c, plans[c['capacity']], executor, keep=True)
                    predictions = {k: v.copy() for k, v in target.items()}
                finally:
                    target.clear()
            observations = {i: o for r in recs for i, o in zip(r['indices'], r['observations'])}
            obs_hash = observation_hash(observations[i] for i in range(len(records)))
            folder, name = reference_name(c).split('/')
            path = {'preflight': preflight, 'batch-check': batch_check,
                    'precision': (args.precision_run / 'predict') if args.precision_run else None}[folder] / name
            with np.load(path, allow_pickle=False) as archive:
                reference = {k: archive[k] for k in ('pred_affine', 'pred_size')}
            report = dict(reference=str(path), observations_match_preflight=obs_hash == expected_hash,
                          comparison=strict_comparison(reference, predictions))
            if not strict_reference(c):
                # No saved reference at this precision/capacity: keep the predictions for the official
                # metric and record the difference; only identical inputs and finite outputs are enforced.
                np.savez_compressed(output / f"predictions-{c['id']}.npz", **predictions)
                finite = all(np.isfinite(v).all() for v in predictions.values())
                report.update(mode='DIAGNOSTIC_NOT_A_GATE', finite=finite,
                              passed=report['observations_match_preflight'] and finite)
                correctness[c['id']] = report
                write(output / 'correctness.json', correctness)
                print(f"{c['id']}: diagnostic vs {path.name}: max |d affine| "
                      f"{report['comparison']['fields']['pred_affine'].get('max_abs_difference')}, inputs+finite "
                      + ('PASS' if report['passed'] else 'FAIL'), flush=True)
                if not report['passed']:
                    raise AssertionError(f"{c['id']}: changed inputs or nonfinite predictions; no timing was run")
                continue
            report['passed'] = report['observations_match_preflight'] and report['comparison']['passed']
            correctness[c['id']] = report
            write(output / 'correctness.json', correctness)
            print(f"{c['id']}: reproduction check " + ('PASS' if report['passed'] else 'FAIL'), flush=True)
            if not report['passed']:
                np.savez_compressed(output / f"predictions-{c['id']}.npz", **predictions)
                raise AssertionError(f"{c['id']} does not reproduce {path.name}; no timing was run")

        for round_index in range(rounds):
            for cid in latin_order(ids, round_index):
                c = by_id[cid]
                label = f'round-{round_index + 1}/{cid}'
                summary['active_pass'] = label
                write(output / 'summary.json', summary)
                frames = plans[c['capacity']]
                stack, executor = contexts(c)
                with stack:
                    stream(c, frames * args.warmup_sweeps, executor)
                    torch.cuda.synchronize(estimator.device)
                    torch.cuda.reset_peak_memory_stats(estimator.device)
                    utc0, raw0 = time.time(), raw_clock()
                    recs, start, end = stream(c, frames * args.sweeps, executor)
                    utc1, raw1 = time.time(), raw_clock()
                    # Read inside the context: leaving it moves PyTorch RADIO back to the GPU,
                    # which would otherwise be counted as this condition's peak.
                    peak = torch.cuda.max_memory_allocated(estimator.device) / 2**20
                wall = end - start
                objects = sum(len(r['indices']) for r in recs)
                tags = dict(round=round_index + 1, condition=cid)
                passes.append(dict(**tags, frames=len(recs), objects=objects, wall_s=wall,
                                   objects_per_s=objects / wall, amortized_ms_per_object=wall * 1e3 / objects,
                                   peak_allocated_MiB=peak,
                                   clocks=clock_agreement(wall, utc1 - utc0, None if raw0 is None else raw1 - raw0)))
                rows = [dict(**tags, sequence=n, **frame_row(r),
                             object_done_ms=statistics.mean((r['completion'][i] - r['prep_start']) * 1e3 for i in r['indices']))
                        for n, r in enumerate(recs)]
                frame_rows.extend(rows)
                p = passes[-1]
                print(f"{label}: {p['objects_per_s']:.2f} objects/s, {statistics.mean(r['frame_ms'] for r in rows):.1f} ms/frame, "
                      f"clock {p['clocks']['status']}", flush=True)
                write(output / 'passes.json', passes)
        summary.pop('active_pass', None)
        result = summarize(passes, frame_rows, table)
        summary['conditions'] = result
        flags = sum(p['clocks']['status'] != 'OK' for p in passes)
        if flags:
            summary['issues'].append(f'{flags} pass(es) with host clock disagreement')
        summary['status'] = 'COMPLETE' if not summary['issues'] else 'REVIEW'
        lines = summary_lines(result) + ['', f'Rounds: {rounds} (cyclic Latin square); sweeps {args.sweeps}; CPUs {cpus}',
                                         'C3-C5 batch engine: strict numerical REVIEW on objects 12/137, no AUC50 decrease (step 31).',
                                         f'Status: {summary["status"]}' + (f' ({"; ".join(summary["issues"])})' if summary['issues'] else '')]
        (output / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        print('\n'.join(lines), flush=True)
    except Exception as exc:
        summary.update(status='OOM' if torch is not None and isinstance(exc, torch.OutOfMemoryError) else 'FAILED',
                       error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)
        write(output / 'passes.json', passes)
        if frame_rows:
            with (output / 'frames.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0]))
                writer.writeheader()
                writer.writerows(frame_rows)


if __name__ == '__main__':
    main()
