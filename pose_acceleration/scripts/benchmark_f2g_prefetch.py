"""CPU-prefetch pipeline: prepare frame n+1 on CPU workers while the GPU runs frame n.

Same 37 frames / 186 objects, inputs preloaded in RAM, pose/size only, FP32/TF32 off.
Pipelines: sequential (baseline), thread-N and process-N workers with a bounded
prefetch queue. GPU work stays in frame order on the main thread, so predictions
must equal the saved validated arrays exactly (strict gate before timing).
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool as BrokenExecutor
from contextlib import ExitStack
import csv
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from benchmark_f2g_frame_batching import (preload, frame_chunks, observation_hash, reference_arrays,
                                          NUMERICAL_STATUS, raw_clock)
from f2g_batch_perf import VARIANTS
from f2g_frame_batches import decode_arrays, strict_comparison
from f2g_pipeline_perf import (validate_plan, parse_model, parse_pipeline, round_schedule, run_stream,
                               frame_row, summarize, summary_lines, clock_agreement)
from run_f2g_batch_preflight import validate_inputs, write, digest

KEYS = ('points', 'rgb', 'rows', 'columns')
_STATE = {}  # set before worker pools start; forked workers inherit it


def _worker_init():
    try:
        import cv2
        cv2.setNumThreads(0)  # avoid OpenCV thread-pool state inherited across fork
    except ImportError:
        pass


def prepare_one(i):
    inputs, prepare = _STATE['inputs'], _STATE['prepare']
    x = inputs[i]
    return prepare(x['rgb'], x['depth'], x['K'], x['mask'], 1., seed=x['seed'], image_size=x['image_size'])


def prepare_frame(indices):
    start = time.perf_counter()  # CLOCK_MONOTONIC on Linux: comparable across processes
    pool = _STATE.get('object_pool')  # I14: optional pool preparing a frame's objects in parallel
    observations = list(pool.map(prepare_one, indices)) if pool is not None else [prepare_one(i) for i in indices]
    return observations, start, time.perf_counter()


def make_executor(kind, workers):
    if kind == 'sequential':
        return None
    if kind == 'thread':
        return ThreadPoolExecutor(max_workers=workers)
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork'),
                               initializer=_worker_init)


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'radio-reference', 'preflight',
                 'batch-check', 'build-report', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--models', nargs='+', default=['both-b1:1', 'both:8'])
    parser.add_argument('--pipelines', nargs='+', default=['sequential', 'thread-1', 'thread-2', 'process-1', 'process-2'])
    parser.add_argument('--depth', type=int, default=2, help='Frames prepared ahead (bounded queue)')
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--sweeps', type=int, default=2)
    parser.add_argument('--warmup-sweeps', type=int, default=1)
    parser.add_argument('--worker-timeout', type=float, default=300.0)
    args = parser.parse_args()
    if min(args.rounds, args.sweeps, args.warmup_sweeps, args.depth) < 1:
        parser.error('rounds, sweeps, warmup-sweeps and depth must be >= 1')
    models, pipelines = validate_plan(args.models, args.pipelines)  # models are parsed (variant, capacity)
    models_text = [f'{v}:{c}' for v, c in models]
    root, output = args.root.resolve(), args.output.resolve()
    preflight, batch_check = args.preflight.resolve(), args.batch_check.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', energy=None, issues=[],
                   scope='CPU-prefetch pipeline throughput/latency; pose/size only; no energy')
    torch = None
    passes, frame_rows, correctness = [], [], {}
    try:
        for name in (Path(__file__).name, 'f2g_pipeline_perf.py', 'f2g_batch_perf.py', 'benchmark_f2g_frame_batching.py',
                     'f2g_frame_batches.py', 'f2g_moe_batched.py', 'f2g_radio_batch.py', 'f2g_radio_trt.py',
                     'run_f2g_batch_preflight.py'):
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
        engines, variants = {}, {v for v, _ in models}
        if variants & {'radio', 'both'}:
            from f2g_radio_batch import checked_batch_build
            engines['batch'], current['batch_engine'] = checked_batch_build(args.build_report, root, base)
        if 'both-b1' in variants:
            from f2g_accuracy_radio import checked_engine
            engines['b1'], current['batch1_engine'] = checked_engine(args.radio_reference.resolve(), root, current, torch)
        cpus = dict(cpu_count=os.cpu_count(), affinity=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                    torch_threads=torch.get_num_threads())
        current.update(variant='prefetch_pipeline_performance', models=models_text, pipelines=pipelines, depth=args.depth,
                       rounds=args.rounds, sweeps=args.sweeps, warmup_sweeps=args.warmup_sweeps, cpus=cpus,
                       return_shape=False, energy=None,
                       numerical_status={v: NUMERICAL_STATUS[v] for v in variants},
                       timing_scope='Frame latency = its CPU prep start to decoded poses (includes queue wait); '
                                    'throughput = objects / stream wall time; inputs preloaded; pool start excluded',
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
        _STATE.update(inputs=preload(config['data_root'], records, image_size, load_frame), prepare=prepare)
        radio = estimator.model.base_model.radio_encoder
        modules = [(n, m) for n, m in estimator.model.base_model.encoder.named_modules() if isinstance(m, MoeMlp)]
        if len(modules) != 8:
            raise ValueError('Expected eight MoE blocks')
        plans = {c: frame_chunks(records, c) for _, c in models}
        target, unavailable = {}, {}

        def run_gpu(indices, chunks, observations):
            obs, completion, device = dict(zip(indices, observations)), {}, estimator.device
            with torch.inference_mode():
                for chunk in chunks:
                    selected = [obs[i] for i in chunk]
                    tensors = [torch.from_numpy(np.stack([getattr(o, k) for o in selected])).to(device) for k in KEYS]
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

        def contexts(variant):
            stack = ExitStack()
            try:
                if variant in ('radio', 'both'):
                    stack.enter_context(batch_radio_context(radio, engines['batch'], estimator.device, image_size, torch))
                elif variant == 'both-b1':
                    stack.enter_context(radio_context(radio, engines['b1'], estimator.device, image_size, torch))
                if VARIANTS[variant][1] == 'batched':
                    stack.enter_context(BatchedMoeContext(modules))
            except BaseException:
                stack.close()
                raise
            return stack

        def timed_stream(frames, executor, keep=False):
            # A stuck worker raises after --worker-timeout instead of hanging the run.
            return run_stream(frames, prepare_frame, run_gpu, executor=executor, depth=args.depth,
                              timeout=args.worker_timeout, keep_observations=keep)

        for round_index in range(args.rounds):
            for (variant, capacity), pipes in round_schedule(models, pipelines, round_index):
                model = f'{variant}:{capacity}'
                with contexts(variant):
                    for pipeline in pipes:
                        kind, workers = parse_pipeline(pipeline)
                        label = f'round-{round_index + 1}/{model}/{pipeline}'
                        if pipeline in unavailable:
                            print(f'{label}: skipped ({unavailable[pipeline]["error"]})', flush=True)
                            continue
                        summary['active_pass'] = label
                        write(output / 'summary.json', summary)
                        executor = make_executor(kind, workers)
                        failed = False
                        try:
                            key = f'{model}/{pipeline}'
                            warm = plans[capacity] * args.warmup_sweeps
                            if key not in correctness:
                                target.update(pred_affine=np.empty((len(records), 4, 4), np.float32),
                                              pred_size=np.empty((len(records), 3), np.float32))
                                try:
                                    recs, _, _ = timed_stream(plans[capacity], executor, keep=True)
                                    predictions = {k: v.copy() for k, v in target.items()}
                                finally:
                                    target.clear()
                                observations = {i: o for r in recs for i, o in zip(r['indices'], r['observations'])}
                                obs_hash = observation_hash(observations[i] for i in range(len(records)))
                                path, reference = reference_arrays(variant, capacity, preflight, batch_check)
                                report = dict(reference=path, observations_match_preflight=obs_hash == expected_hash,
                                              comparison=strict_comparison(reference, predictions))
                                report['passed'] = report['observations_match_preflight'] and report['comparison']['passed']
                                correctness[key] = report
                                write(output / 'correctness.json', correctness)
                                print(f'{key}: reproduction check ' + ('PASS' if report['passed'] else 'FAIL'), flush=True)
                                if not report['passed']:
                                    np.savez_compressed(output / f'predictions-{variant}-{capacity}-{pipeline}.npz', **predictions)
                                    raise AssertionError(f'{key} does not reproduce its saved validated predictions')
                                warm = plans[capacity] * max(args.warmup_sweeps - 1, 0)
                            if warm:
                                timed_stream(warm, executor)
                            torch.cuda.synchronize(estimator.device)
                            torch.cuda.reset_peak_memory_stats(estimator.device)
                            utc0, raw0 = time.time(), raw_clock()
                            recs, start, end = timed_stream(plans[capacity] * args.sweeps, executor)
                            utc1, raw1 = time.time(), raw_clock()
                        except (FutureTimeout, BrokenExecutor) as exc:
                            if kind != 'process':
                                raise
                            # Forked workers can deadlock on state inherited from CUDA/TensorRT threads.
                            # Record it, kill the workers and continue with the other pipelines.
                            failed = True
                            unavailable[pipeline] = dict(label=label, error=repr(exc))
                            summary.setdefault('unavailable_pipelines', {})[pipeline] = unavailable[pipeline]
                            summary['issues'].append(f'{pipeline} unavailable: {exc!r}')
                            print(f'{label}: worker failure, pipeline skipped from now on: {exc!r}', flush=True)
                        finally:
                            if executor is not None:
                                if failed:
                                    for process in list(getattr(executor, '_processes', {}).values()):
                                        process.terminate()
                                    executor.shutdown(wait=False, cancel_futures=True)
                                else:
                                    executor.shutdown(wait=True, cancel_futures=True)
                        if failed:
                            write(output / 'summary.json', summary)
                            continue
                        wall = end - start
                        objects = sum(len(r['indices']) for r in recs)
                        tags = dict(round=round_index + 1, model=model, pipeline=pipeline)
                        passes.append(dict(**tags, frames=len(recs), objects=objects, wall_s=wall,
                                           objects_per_s=objects / wall, frames_per_s=len(recs) / wall,
                                           amortized_ms_per_object=wall * 1e3 / objects,
                                           peak_allocated_MiB=torch.cuda.max_memory_allocated(estimator.device) / 2**20,
                                           clocks=clock_agreement(wall, utc1 - utc0, None if raw0 is None else raw1 - raw0)))
                        rows = [dict(**tags, sequence=n, **frame_row(r)) for n, r in enumerate(recs)]
                        frame_rows.extend(rows)
                        p = passes[-1]
                        print(f"{label}: {p['objects_per_s']:.2f} objects/s, "
                              f"{sum(r['frame_ms'] for r in rows) / len(rows):.1f} ms/frame, clock {p['clocks']['status']}",
                              flush=True)
                        write(output / 'passes.json', passes)
        summary.pop('active_pass', None)
        result = summarize(passes, frame_rows)
        summary['configurations'] = result
        flags = sum(p['clocks']['status'] != 'OK' for p in passes)
        if flags:
            summary['issues'].append(f'{flags} pass(es) with host clock disagreement')
        summary['status'] = 'COMPLETE' if not summary['issues'] else 'REVIEW'
        lines = summary_lines(result) + ['', f'CPUs: {cpus}; prefetch depth {args.depth}',
                                         'Numerical status: ' + '; '.join(f'{v}: {NUMERICAL_STATUS[v]}' for v in sorted(variants)),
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
            with (output / 'frames.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(frame_rows[0]))
                writer.writeheader()
                writer.writerows(frame_rows)


if __name__ == '__main__':
    main()
