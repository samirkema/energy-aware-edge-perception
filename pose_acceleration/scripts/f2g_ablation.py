"""Pure helpers for the A3 cumulative ablation (one session, Latin-square rounds).

No torch import. Conditions, schedule and statistics are CPU-testable.
"""
import statistics

from f2g_batch_perf import describe

# id, label, RADIO backend, MoE, capacity, pipeline ('sequential' or 'thread-1'), prefetch depth, previous id
CONDITIONS = (
    ('C0', 'Original (PyTorch RADIO, original MoE), batch 1', 'pytorch', 'original', 1, 'sequential', 0, None),
    ('C1', '+ TensorRT RADIO FP32 (accepted batch-1 engine)', 'trt-b1', 'original', 1, 'sequential', 0, 'C0'),
    ('C2', '+ batched MoE (accepted combined)', 'trt-b1', 'batched', 1, 'sequential', 0, 'C1'),
    ('C3', '+ whole-frame batching (batch engine 1/4/6)', 'trt-batch', 'batched', 8, 'sequential', 0, 'C2'),
    ('C4', '+ CPU prefetch, depth 2', 'trt-batch', 'batched', 8, 'thread-1', 2, 'C3'),
    ('C5', 'CPU prefetch, depth 1 (latency trade-off point)', 'trt-batch', 'batched', 8, 'thread-1', 1, 'C3'),
    ('C6', 'Batched MoE only (auxiliary A1 comparison)', 'pytorch', 'batched', 1, 'sequential', 0, 'C0'),
    # O1 part 2: final configuration (C5) with each reduced-precision RADIO engine accepted by the AUC50 rule.
    ('C7', 'Final configuration, TF32 RADIO engine', 'prec-tf32', 'batched', 8, 'thread-1', 1, 'C5'),
    ('C8', 'Final configuration, FP16 RADIO engine', 'prec-fp16', 'batched', 8, 'thread-1', 1, 'C5'),
    ('C9', 'Final configuration, mixed FP16 RADIO engine', 'prec-mixed', 'batched', 8, 'thread-1', 1, 'C5'),
    # I14: C9 with the objects of a frame prepared in parallel (same computation, so same reference predictions).
    ('C10', 'Mixed final configuration + parallel object preparation, 4 threads', 'prec-mixed', 'batched', 8,
     'thread-1+obj-thread-4', 1, 'C9'),
    ('C11', 'Mixed final configuration + parallel object preparation, 4 processes', 'prec-mixed', 'batched', 8,
     'thread-1+obj-process-4', 1, 'C9'),
    # Rebuttal (Dec 9): stronger baseline and precision-only control. No saved reference at this
    # precision/capacity, so their pre-timing comparison is a recorded diagnostic, not a gate.
    ('C12', 'Original in BF16 autocast (upstream evaluation precision), batch 1', 'pytorch-bf16', 'original', 1,
     'sequential', 0, 'C0'),
    ('C13', 'Mixed FP16 RADIO engine only (original MoE, batch 1, no prefetch)', 'prec-mixed', 'original', 1,
     'sequential', 0, 'C0'),
)
DIAGNOSTIC_IDS = ('C12', 'C13')
# Camera-ready: C9 with sparse top-2 expert execution (f2g_moe_sparse.py). The probe
# gpu-headroom-20261209-205147-303594257 matched the saved mixed predictions within the strict
# tolerance, so C14 is gated strictly against the same reference as C9.
CONDITIONS = CONDITIONS + (
    ('C14', 'Mixed final configuration + sparse top-2 MoE', 'prec-mixed', 'sparse', 8, 'thread-1', 1, 'C9'),
)
DEFAULT_IDS = ('C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6')  # the A3 table; C7-C9 only when selected
FIELDS = ('id', 'label', 'radio', 'moe', 'capacity', 'pipeline', 'depth', 'previous')


def conditions(selected=None):
    table = [dict(zip(FIELDS, row)) for row in CONDITIONS]
    if not selected:
        selected = DEFAULT_IDS
    if selected:
        unknown = set(selected) - {c['id'] for c in table}
        if unknown:
            raise ValueError('Unknown conditions: ' + ', '.join(sorted(unknown)))
        table = [c for c in table if c['id'] in selected]
    ids = {c['id'] for c in table}
    if 'C0' not in ids:
        raise ValueError('C0 is required as the paired baseline')
    for c in table:
        if c['radio'] == 'trt-b1' and c['capacity'] != 1:
            raise ValueError('The batch-1 engine supports capacity 1 only')
    return table


def reference_name(condition):
    """Saved validated predictions each condition must reproduce strictly before timing.

    For DIAGNOSTIC_IDS the closest saved predictions are compared but not enforced (see strict_reference).
    """
    if condition['radio'] == 'pytorch-bf16':
        return 'preflight/original-capacity-1.npz'
    if condition['radio'].startswith('prec-'):
        return f"precision/{condition['radio'][5:]}-capacity-8.npz"
    if condition['radio'] == 'trt-batch':
        return f"batch-check/both-capacity-{condition['capacity']}.npz"
    variant = 'moe' if condition['radio'] == 'pytorch' and condition['moe'] == 'batched' else 'original'
    return f"preflight/{variant}-capacity-{condition['capacity']}.npz"


def strict_reference(condition):
    return condition['id'] not in DIAGNOSTIC_IDS


def latin_order(ids, round_index):
    """Cyclic Latin square: over len(ids) rounds every condition takes every position once."""
    shift = round_index % len(ids)
    return list(ids[shift:]) + list(ids[:shift])


def summarize(passes, frames, table):
    by_round = {(p['round'], p['condition']): p for p in passes}
    out = {}
    for c in table:
        mine = [p for p in passes if p['condition'] == c['id']]
        if not mine:
            continue
        rows = [f for f in frames if f['condition'] == c['id']]

        def paired(base_id):
            if base_id is None:
                return None
            ratios = [p['objects_per_s'] / by_round[(p['round'], base_id)]['objects_per_s']
                      for p in mine if (p['round'], base_id) in by_round]
            return dict(median=statistics.median(ratios), min=min(ratios), max=max(ratios),
                        rounds=len(ratios)) if ratios else None

        out[c['id']] = dict(
            label=c['label'], capacity=c['capacity'], pipeline=c['pipeline'], depth=c['depth'], rounds=len(mine),
            objects_per_s=describe([p['objects_per_s'] for p in mine]),
            speedup_vs_C0=paired('C0'), speedup_vs_previous=paired(c['previous']), previous=c['previous'],
            frame_latency_ms=describe([f['frame_ms'] for f in rows]),
            prep_ms=describe([f['prep_ms'] for f in rows]), queue_ms=describe([f['queue_ms'] for f in rows]),
            gpu_ms=describe([f['gpu_ms'] for f in rows]),
            object_completion_ms=describe([f['object_done_ms'] for f in rows]),
            peak_torch_allocated_MiB=max(p['peak_allocated_MiB'] for p in mine),
            clock_flags=sum(p['clocks']['status'] != 'OK' for p in mine))
    return out


def summary_lines(result):
    lines = ['A3 cumulative ablation (pose/size, FP32 unless the label says otherwise, TF32 off, 37 frames / 186 objects)',
             'objects/s and speedups: median over rounds (same-round ratios); latency: pooled frames, ms', '',
             f"{'cond':5} {'obj/s':>7} {'x C0':>6} {'x prev':>7} {'frame':>7} {'p95':>7} {'obj done':>9} "
             f"{'queue':>7} {'GPU':>7} {'MiB':>6}  description"]
    for cid, s in result.items():
        prev = s['speedup_vs_previous']
        lines.append(f"{cid:5} {s['objects_per_s']['p50']:7.2f} {s['speedup_vs_C0']['median']:6.3f} "
                     f"{(prev or {}).get('median', float('nan')):7.3f} {s['frame_latency_ms']['mean']:7.1f} "
                     f"{s['frame_latency_ms']['p95']:7.1f} {s['object_completion_ms']['mean']:9.1f} "
                     f"{s['queue_ms']['mean']:7.1f} {s['gpu_ms']['mean']:7.1f} {s['peak_torch_allocated_MiB']:6.0f}  "
                     f"{s['label']}" + (f" (vs {s['previous']})" if s['previous'] else ''))
    return lines
