"""Pure helpers for the CPU-prefetch (pipeline parallelism) benchmark.

No torch import: configuration parsing, the bounded prefetch stream and the
statistics are CPU-testable with fake preparation/GPU functions.
"""
from collections import deque
import statistics
import time

from f2g_batch_perf import VARIANTS, describe, clock_agreement  # noqa: F401  (re-exported)

PIPELINE_KINDS = ('sequential', 'thread', 'process')


def parse_model(text):
    """'both:8' -> ('both', 8). The batch-1 engine only supports capacity 1."""
    variant, _, capacity = text.partition(':')
    if variant not in VARIANTS or not capacity.isdigit() or int(capacity) < 1:
        raise ValueError('Model must look like variant:capacity, e.g. both:8; got ' + repr(text))
    if variant == 'both-b1' and int(capacity) != 1:
        raise ValueError('both-b1 supports capacity 1 only')
    return variant, int(capacity)


def parse_pipeline(text):
    """'sequential' -> ('sequential', 0); 'thread-2' -> ('thread', 2)."""
    if text == 'sequential':
        return 'sequential', 0
    kind, _, workers = text.partition('-')
    if kind not in PIPELINE_KINDS[1:] or not workers.isdigit() or int(workers) < 1:
        raise ValueError('Pipeline must be sequential, thread-N or process-N; got ' + repr(text))
    return kind, int(workers)


def validate_plan(models, pipelines):
    models = [parse_model(m) for m in models]
    pipes = [parse_pipeline(p) for p in pipelines]
    if len(set(models)) != len(models) or len(set(pipes)) != len(pipes) or not models:
        raise ValueError('Duplicate or empty models/pipelines')
    if ('sequential', 0) not in pipes:
        raise ValueError('The sequential pipeline is required as the paired baseline')
    return models, pipelines


def round_schedule(models, pipelines, round_index):
    """Rotate model order and pipeline order every round.

    Pipelines of one model stay contiguous so its engine/packed weights load once per round.
    """
    shift_m = round_index % len(models)
    shift_p = round_index % len(pipelines)
    return [(model, pipelines[shift_p:] + pipelines[:shift_p]) for model in models[shift_m:] + models[:shift_m]]


def run_stream(frames, prepare_frame, run_gpu, executor=None, depth=2, clock=time.perf_counter,
               timeout=None, keep_observations=False):
    """Process frames in order; optionally prepare up to `depth` frames ahead on `executor`.

    prepare_frame(indices) -> (observations, prep_start, prep_end), timestamps from `clock`.
    run_gpu(indices, chunks, observations) -> per-object completion clock values.
    A worker result not ready within `timeout` seconds raises instead of hanging.
    Returns (records, wall_start, wall_end). Order of GPU work always equals frame order.
    """
    if depth < 1:
        raise ValueError('depth must be >= 1')
    records, pending, position = [], deque(), 0
    wall_start = clock()

    def submit():
        nonlocal position
        frame, indices, chunks = frames[position]
        pending.append((frame, indices, chunks, clock(), executor.submit(prepare_frame, indices)))
        position += 1

    if executor is not None:
        while position < len(frames) and len(pending) < depth:
            submit()
    for index in range(len(frames)):
        if executor is None:
            frame, indices, chunks = frames[index]
            submitted = clock()
            observations, prep_start, prep_end = prepare_frame(indices)
        else:
            frame, indices, chunks, submitted, future = pending.popleft()
            observations, prep_start, prep_end = future.result(timeout)
            if position < len(frames):
                submit()  # keep the queue full while the GPU works on this frame
        gpu_start = clock()
        completion = run_gpu(indices, chunks, observations)
        done = clock()
        records.append(dict(frame=frame, indices=indices, chunks=chunks, submitted=submitted,
                            prep_start=prep_start, prep_end=prep_end, gpu_start=gpu_start,
                            done=done, completion=completion,
                            observations=observations if keep_observations else None))
    return records, wall_start, clock()


def frame_row(record):
    ms = lambda a, b: (b - a) * 1e3
    return dict(frame=record['frame'], objects=len(record['indices']), calls=len(record['chunks']),
                prep_ms=ms(record['prep_start'], record['prep_end']),
                queue_ms=ms(record['prep_end'], record['gpu_start']),
                gpu_ms=ms(record['gpu_start'], record['done']),
                frame_ms=ms(record['prep_start'], record['done']),
                submitted_to_done_ms=ms(record['submitted'], record['done']))


def summarize(passes, frames):
    """Per model/pipeline: throughput (median over rounds) and paired speedup vs sequential."""
    keys = list(dict.fromkeys((p['model'], p['pipeline']) for p in passes))
    index = {(p['round'], p['model'], p['pipeline']): p for p in passes}
    out = {}
    for model, pipeline in keys:
        mine = [p for p in passes if (p['model'], p['pipeline']) == (model, pipeline)]
        rows = [f for f in frames if (f['model'], f['pipeline']) == (model, pipeline)]
        ratios = [p['objects_per_s'] / index[(p['round'], model, 'sequential')]['objects_per_s']
                  for p in mine if (p['round'], model, 'sequential') in index]
        out[f'{model}/{pipeline}'] = dict(
            model=model, pipeline=pipeline, rounds=len(mine), frames_measured=len(rows),
            objects_per_s=describe([p['objects_per_s'] for p in mine]),
            amortized_ms_per_object=describe([p['amortized_ms_per_object'] for p in mine]),
            speedup_vs_sequential=dict(median=statistics.median(ratios), min=min(ratios), max=max(ratios),
                                       rounds=len(ratios)) if ratios else None,
            frame_latency_ms=describe([f['frame_ms'] for f in rows]),
            prep_ms=describe([f['prep_ms'] for f in rows]),
            queue_ms=describe([f['queue_ms'] for f in rows]),
            gpu_ms=describe([f['gpu_ms'] for f in rows]),
            peak_torch_allocated_MiB=max(p['peak_allocated_MiB'] for p in mine),
            clock_flags=sum(p['clocks']['status'] != 'OK' for p in mine))
    return out


def summary_lines(result):
    lines = ['CPU prefetch pipeline (pose/size, FP32, TF32 off)',
             'objects/s and speedup: median over rounds; per-frame times: pooled means (ms)', '',
             f"{'configuration':26} {'obj/s':>8} {'x seq':>7} {'frame':>8} {'p95':>8} {'prep':>7} {'queue':>7} {'GPU':>7}"]
    for name, s in result.items():
        speed = (s['speedup_vs_sequential'] or {}).get('median', float('nan'))
        lines.append(f"{name:26} {s['objects_per_s']['p50']:8.2f} {speed:7.3f} {s['frame_latency_ms']['mean']:8.1f} "
                     f"{s['frame_latency_ms']['p95']:8.1f} {s['prep_ms']['mean']:7.1f} {s['queue_ms']['mean']:7.1f} "
                     f"{s['gpu_ms']['mean']:7.1f}")
    return lines
