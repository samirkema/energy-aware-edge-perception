"""Pure helpers for the same-frame batching latency/throughput benchmark.

No torch import: schedules, plan de-duplication and statistics are CPU-testable.
"""
import statistics

from f2g_frame_batches import frame_batches

# variant -> (RADIO backend, MoE implementation, reference predictions)
VARIANTS = {
    'original': ('PyTorch FP32', 'original', 'preflight original-capacity-{c}'),
    'moe': ('PyTorch FP32', 'batched', 'preflight moe-capacity-{c}'),
    'radio': ('TensorRT FP32 batch engine 1/4/6', 'original', 'batch-check radio-capacity-{c}'),
    'both': ('TensorRT FP32 batch engine 1/4/6', 'batched', 'batch-check both-capacity-{c}'),
    'both-b1': ('TensorRT FP32 accepted batch-1 engine', 'batched', 'preflight original-capacity-1'),
}
BATCH1_ONLY = {'both-b1'}


def configurations(variants, capacities):
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown or not variants:
        raise ValueError('Unknown or empty variants: ' + ', '.join(unknown))
    if len(set(variants)) != len(variants) or len(set(capacities)) != len(capacities):
        raise ValueError('Duplicate variants or capacities')
    if not capacities or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in capacities):
        raise ValueError('Capacities must be positive integers')
    if 1 not in capacities:
        raise ValueError('Capacity 1 is required as the paired baseline')
    return [(v, c) for v in variants for c in sorted(capacities) if v not in BATCH1_ONLY or c == 1]


def distinct_capacities(records, capacities):
    """Drop capacities whose same-frame plan equals a smaller one (e.g. 16 == 8 here)."""
    kept, aliases, seen = [], {}, {}
    for capacity in sorted(capacities):
        key = tuple(map(tuple, frame_batches(records, capacity)))
        if key in seen:
            aliases[capacity] = seen[key]
        else:
            seen[key] = capacity
            kept.append(capacity)
    return kept, aliases


def round_schedule(configs, round_index):
    """Rotate variant order each round; alternate capacity direction on odd rounds.

    Capacities of one variant stay contiguous so engines/packed weights are
    loaded once per variant per round (setup excluded from timing).
    """
    variants = list(dict.fromkeys(v for v, _ in configs))
    shift = round_index % len(variants)
    order = variants[shift:] + variants[:shift]
    schedule = []
    for variant in order:
        caps = sorted(c for v, c in configs if v == variant)
        schedule.append((variant, caps[::-1] if round_index % 2 else caps))
    return schedule


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def describe(values):
    if not values:
        return None
    return dict(mean=statistics.mean(values), p50=statistics.median(values),
                p95=percentile(values, .95), max=max(values), count=len(values))


def clock_agreement(perf_s, utc_s, raw_s=None):
    difference = abs(perf_s - utc_s) / utc_s * 100 if utc_s > 0 else None
    raw_difference = abs(perf_s - raw_s) / raw_s * 100 if raw_s else None
    ok = difference is not None and difference <= 1 and (raw_difference is None or raw_difference <= 1)
    return dict(perf_s=perf_s, utc_s=utc_s, raw_s=raw_s, perf_vs_utc_pct=difference,
                perf_vs_raw_pct=raw_difference, status='OK' if ok else 'REVIEW')


def summarize(passes, frames, objects):
    """Per configuration: pooled frame/object latency and per-round throughput.

    Speedups are medians of same-round ratios (objects/s), never ratios of pooled means.
    """
    configs = list(dict.fromkeys((p['variant'], p['capacity']) for p in passes))
    by_round = {(p['round'], p['variant'], p['capacity']): p for p in passes}
    out = {}
    for variant, capacity in configs:
        mine = [p for p in passes if (p['variant'], p['capacity']) == (variant, capacity)]
        rows = [f for f in frames if (f['variant'], f['capacity']) == (variant, capacity)]
        objs = [o for o in objects if (o['variant'], o['capacity']) == (variant, capacity)]

        def paired(base_variant):
            ratios = []
            for p in mine:
                base = by_round.get((p['round'], base_variant, 1))
                if base is not None:
                    ratios.append(p['objects_per_s'] / base['objects_per_s'])
            return dict(median=statistics.median(ratios), min=min(ratios), max=max(ratios),
                        rounds=len(ratios)) if ratios else None

        out[f'{variant}/capacity-{capacity}'] = dict(
            variant=variant, capacity=capacity,
            actual_batch_sizes=mine[0]['actual_batch_sizes'], calls_per_sweep=mine[0]['calls_per_sweep'],
            rounds=len(mine), frames_measured=len(rows), objects_measured=len(objs),
            objects_per_s=describe([p['objects_per_s'] for p in mine]),
            frames_per_s=describe([p['frames_per_s'] for p in mine]),
            amortized_ms_per_object=describe([p['amortized_ms_per_object'] for p in mine]),
            frame_latency_ms=describe([f['frame_ms'] for f in rows]),
            frame_prep_ms=describe([f['prep_ms'] for f in rows]),
            frame_gpu_section_ms=describe([f['gpu_host_ms'] for f in rows]),
            frame_cuda_event_ms=describe([f['cuda_ms'] for f in rows]),
            object_completion_ms=describe([o['completion_ms'] for o in objs]),
            throughput_speedup_vs_own_capacity1=paired(variant),
            throughput_speedup_vs_original_capacity1=paired('original'),
            peak_torch_allocated_MiB=max(p['peak_allocated_MiB'] for p in mine),
            device_used_MiB_sample_max=max(p['device_used_MiB_sample'] for p in mine),
            clock_flags=sum(p['clocks']['status'] != 'OK' for p in mine))
    return out


def summary_lines(result):
    lines = ['Same-frame batching latency/throughput (pose/size, FP32, TF32 off)',
             'objects/s and speedup: median over rounds; latency: pooled frames (mean / p95 ms)', '']
    header = f"{'configuration':24} {'sizes':>12} {'obj/s':>8} {'x own c1':>9} {'x orig c1':>9} " \
             f"{'frame ms':>9} {'p95':>8} {'GPU ms':>8} {'obj done':>9} {'TorchMiB':>9}"
    lines.append(header)
    for name, s in result.items():
        sizes = '+'.join(f'{k}x{v}' for k, v in s['actual_batch_sizes'].items())
        own = s['throughput_speedup_vs_own_capacity1']
        orig = s['throughput_speedup_vs_original_capacity1']
        lines.append(f"{name:24} {sizes:>12} {s['objects_per_s']['p50']:8.2f} "
                     f"{(own or {}).get('median', float('nan')):9.3f} {(orig or {}).get('median', float('nan')):9.3f} "
                     f"{s['frame_latency_ms']['mean']:9.2f} {s['frame_latency_ms']['p95']:8.2f} "
                     f"{s['frame_gpu_section_ms']['mean']:8.2f} {s['object_completion_ms']['mean']:9.2f} "
                     f"{s['peak_torch_allocated_MiB']:9.1f}")
    return lines
