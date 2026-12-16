"""Pure helpers for the camera-rate (fixed arrival rate) latency benchmark.

No torch import. Frames arrive at fixed times k / rate, like a camera. Latency is
measured from a frame's arrival to its decoded poses. Nothing is dropped: a frame
that cannot start yet waits (upstream buffering), and that wait counts as latency.
"""
import queue
import statistics
import threading
import time

from f2g_batch_perf import describe, percentile


def run_paced(frames, rate, prepare_frame, run_gpu, executor=None, depth=1, timeout=None,
              clock=time.perf_counter, sleep=time.sleep, lead_s=0.05):
    """Process frames arriving at `rate` frames/s.

    Sequential (executor None): wait for each frame's arrival, prepare, run the GPU.
    Prefetch: a feeder thread submits each frame to `executor` at its arrival, with at most
    `depth` frames submitted but not yet taken by the GPU; the main thread runs the GPU in order.
    Returns a list of per-frame records with clock timestamps.
    """
    if rate <= 0 or depth < 1:
        raise ValueError('rate must be > 0 and depth >= 1')
    start = clock() + lead_s
    arrivals = [start + k / rate for k in range(len(frames))]

    def wait_until(t):
        delay = t - clock()
        if delay > 0:
            sleep(delay)

    records = []
    if executor is None:
        for k, (frame, indices, chunks) in enumerate(frames):
            wait_until(arrivals[k])
            observations, prep_start, prep_end = prepare_frame(indices)
            gpu_start = clock()
            completion = run_gpu(indices, chunks, observations)
            records.append(dict(frame=frame, indices=indices, arrival=arrivals[k], submitted=prep_start,
                                prep_start=prep_start, prep_end=prep_end, gpu_start=gpu_start, done=clock(),
                                completion=completion))
        return records

    handoff, slots, stop = queue.Queue(), threading.Semaphore(depth), threading.Event()

    def feeder():
        try:
            for k, (frame, indices, chunks) in enumerate(frames):
                wait_until(arrivals[k])
                while not slots.acquire(timeout=0.1):
                    if stop.is_set():
                        return
                handoff.put((k, clock(), executor.submit(prepare_frame, indices)))
        except BaseException as exc:  # surfaced in the main thread
            handoff.put(exc)

    thread = threading.Thread(target=feeder, daemon=True)
    thread.start()
    try:
        for k, (frame, indices, chunks) in enumerate(frames):
            item = handoff.get(timeout=timeout)
            if isinstance(item, BaseException):
                raise item
            index, submitted, future = item
            if index != k:
                raise RuntimeError('Frames handed to the GPU out of order')
            observations, prep_start, prep_end = future.result(timeout)
            slots.release()  # the frame leaves the bounded queue for the GPU
            gpu_start = clock()
            completion = run_gpu(indices, chunks, observations)
            records.append(dict(frame=frame, indices=indices, arrival=arrivals[k], submitted=submitted,
                                prep_start=prep_start, prep_end=prep_end, gpu_start=gpu_start, done=clock(),
                                completion=completion))
    finally:
        stop.set()
        thread.join(timeout=5)
    return records


def pass_metrics(records, rate, period=None):
    """period = frames per sweep. Backlog growth compares the SAME frames in the last vs first
    sweep, so frame content (4- vs 6-object frames) cannot masquerade as growth."""
    ms = lambda a, b: (b - a) * 1e3
    latency = [ms(r['arrival'], r['done']) for r in records]
    objects = [ms(r['arrival'], r['completion'][i]) for r in records for i in r['indices']]
    if len(records) < 2:
        raise ValueError('Need at least two frames')
    if period and len(latency) >= 2 * period:
        last = len(latency) // period * period - period
        growth = statistics.mean(latency[last + k] - latency[k] for k in range(period))
    else:  # single sweep: first vs last quarter (sensitive to frame mix; reported as such)
        quarter = max(len(latency) // 4, 1)
        growth = statistics.mean(latency[-quarter:]) - statistics.mean(latency[:quarter])
    # Completion rate between first and last frame: N-1 intervals (N/span would overstate it).
    achieved = (len(records) - 1) / (records[-1]['done'] - records[0]['done'])
    return dict(offered_fps=rate, achieved_fps=achieved, keeps_up=bool(achieved >= 0.97 * rate and growth < 100),
                latency_growth_ms=growth, frames=len(records),
                latency_mean_ms=statistics.mean(latency), latency_p50_ms=statistics.median(latency),
                latency_p95_ms=percentile(latency, .95), latency_max_ms=max(latency),
                object_latency_mean_ms=statistics.mean(objects),
                wait_before_prep_ms=statistics.mean(ms(r['arrival'], r['prep_start']) for r in records),
                prep_ms=statistics.mean(ms(r['prep_start'], r['prep_end']) for r in records),
                queue_ms=statistics.mean(ms(r['prep_end'], r['gpu_start']) for r in records),
                gpu_ms=statistics.mean(ms(r['gpu_start'], r['done']) for r in records)), latency


def summarize(passes, latencies):
    """Per condition and rate: medians over rounds, pooled latency percentiles."""
    keys = list(dict.fromkeys((p['condition'], p['offered_fps']) for p in passes))
    out = {}
    for condition, rate in keys:
        mine = [p for p in passes if (p['condition'], p['offered_fps']) == (condition, rate)]
        pooled = [v for p in mine for v in latencies[(p['round'], condition, rate)]]
        med = lambda key: statistics.median(p[key] for p in mine)
        out[f'{condition}@{rate:g}fps'] = dict(
            condition=condition, offered_fps=rate, rounds=len(mine), achieved_fps=med('achieved_fps'),
            keeps_up_all_rounds=all(p['keeps_up'] for p in mine), latency_growth_ms=med('latency_growth_ms'),
            latency_ms=describe(pooled), object_latency_mean_ms=med('object_latency_mean_ms'),
            wait_before_prep_ms=med('wait_before_prep_ms'), prep_ms=med('prep_ms'), queue_ms=med('queue_ms'),
            gpu_ms=med('gpu_ms'), clock_flags=sum(p['clocks']['status'] != 'OK' for p in mine))
    return out


def summary_lines(result, labels):
    lines = ['Camera-rate latency (frames arrive at a fixed rate; latency = arrival -> decoded poses)',
             'achieved fps and growth: median over rounds; latency: pooled frames, ms', '',
             f"{'condition@rate':16} {'achieved':>9} {'keeps up':>9} {'p50':>7} {'p95':>7} {'max':>8} "
             f"{'growth':>8} {'wait':>7} {'queue':>7} {'GPU':>7}"]
    for name, s in result.items():
        lat = s['latency_ms']
        lines.append(f"{name:16} {s['achieved_fps']:9.2f} {'yes' if s['keeps_up_all_rounds'] else 'NO':>9} "
                     f"{lat['p50']:7.0f} {lat['p95']:7.0f} {lat['max']:8.0f} {s['latency_growth_ms']:8.0f} "
                     f"{s['wait_before_prep_ms']:7.0f} {s['queue_ms']:7.0f} {s['gpu_ms']:7.0f}")
    lines += [''] + [f'{cid}: {label}' for cid, label in labels.items()]
    return lines
