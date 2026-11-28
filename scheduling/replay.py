"""Replay arrival traces through FIFO / EDF / fixed batching and write curves (CPU only).

Service times come from either
  --trace-dir   measured per-frame CSVs (evaluation/run.py perf: run_XX.csv with pre_ms,
                infer_ms, post_ms). Accelerator cost = infer_ms + post_ms of each frame, in
                order (batch 1 only); pre-processing = median pre_ms on CPU workers.
  --synthetic-batch-costs "1:12,2:15,4:21"   explicitly synthetic batch costs (ms).
Outputs carry cost_source and cost_measured so measured and synthetic results never mix.

Example
  python3 -m scheduling.replay --trace-dir results/perf/yolo26n-pytorch-fp32-640/visdrone \
      --rates 20 40 60 80 --slo-ms 50 --out results/scheduling
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

from .core import EDF, FIFO, CostTable, FixedBatch, Limits, Request, TraceCost, records_as_dicts, simulate


# ------------------------------------------------------------------- arrival generators
def periodic(rate_hz, window_ms, slo_ms=None, offset_ms=0.0):
    period = 1000.0 / rate_hz
    n = int(math.ceil((window_ms - offset_ms) / period))
    return [Request(i, offset_ms + i * period, None if slo_ms is None else offset_ms + i * period + slo_ms,
                    sample_id=f'frame-{i}') for i in range(n) if offset_ms + i * period < window_ms]


def poisson(rate_hz, window_ms, slo_ms=None, seed=0):
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(rate_hz / 1000.0)
        if t >= window_ms:
            return out
        out.append(Request(len(out), t, None if slo_ms is None else t + slo_ms, sample_id=f'req-{len(out)}'))


def burst(n, at_ms=0.0, slo_ms=None):
    return [Request(i, at_ms, None if slo_ms is None else at_ms + slo_ms, sample_id=f'burst-{i}') for i in range(n)]


# ---------------------------------------------------------------------- measured traces
def load_frame_trace(trace_dir):
    """Accelerator (infer + post) and CPU pre-processing times from run_XX.csv files."""
    acc, pre, files = [], [], sorted(Path(trace_dir).glob('run_*.csv'))
    if not files:
        raise FileNotFoundError(f'no run_*.csv in {trace_dir}')
    for f in files:
        with f.open() as fh:
            for row in csv.DictReader(fh):
                acc.append(float(row['infer_ms']) + float(row['post_ms']))
                pre.append(float(row['pre_ms']))
    return acc, statistics.median(pre), [str(f) for f in files]


def parse_costs(text):
    return {int(k): float(v) for k, v in (p.split(':') for p in text.split(','))}


def run_grid(rates, policies, cost_factory, *, window_ms, slo_ms, pre_ms, pre_workers, limits_for,
             seeds, arrival):
    rows, traces = [], []
    for rate in rates:
        for seed in seeds:
            reqs = poisson(rate, window_ms, slo_ms, seed) if arrival == 'poisson' else periodic(rate, window_ms, slo_ms)
            for pol in policies:
                res = simulate(reqs, pol, cost_factory(), limits_for(pol), window_ms=window_ms, pre_ms=pre_ms,
                               pre_workers=pre_workers, experiment_id='replay', run_id=f'{pol.name}-r{rate}-s{seed}',
                               config_id=pol.name)
                m = res.metrics()
                rows.append(dict(offered_rps=rate, seed=seed, arrival=arrival, slo_ms=slo_ms, window_ms=window_ms,
                                 pre_ms=pre_ms, pre_workers=pre_workers, **m))
                traces.extend(records_as_dicts(res))
    return rows, traces


def plot(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for pol in sorted({r['policy'] for r in rows}):
        rs = sorted((r for r in rows if r['policy'] == pol), key=lambda r: r['offered_rps'])
        rates = sorted({r['offered_rps'] for r in rs})
        def med(key):
            return [statistics.median([r[key] for r in rs if r['offered_rps'] == x]) for x in rates]
        axes[0].plot(rates, med('latency_p95_ms'), marker='o', label=pol)
        axes[1].plot(rates, med('goodput_rps'), marker='o', label=pol)
        axes[2].plot(rates, med('deadline_miss_rate'), marker='o', label=pol)
    for ax, t in zip(axes, ('p95 latency (ms)', 'goodput (on-time completions/s)', 'deadline miss rate')):
        ax.set_xlabel('offered load (requests/s)')
        ax.set_title(t, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    src = rows[0]['cost_source']
    fig.suptitle(f'Replay ({"MEASURED" if rows[0]["cost_measured"] else "SYNTHETIC"} service times: {src}); '
                 f'median over seeds', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--trace-dir')
    src.add_argument('--synthetic-batch-costs')
    ap.add_argument('--rates', type=float, nargs='+', required=True, help='offered requests/s')
    ap.add_argument('--slo-ms', type=float, default=None)
    ap.add_argument('--window-ms', type=float, default=10_000)
    ap.add_argument('--queue-capacity', type=int, default=32)
    ap.add_argument('--batch', type=int, default=4, help='fixed batch size (synthetic costs only)')
    ap.add_argument('--batch-wait-ms', type=float, default=10)
    ap.add_argument('--pre-ms', type=float, default=None, help='override CPU pre-processing ms')
    ap.add_argument('--pre-workers', type=int, default=1)
    ap.add_argument('--arrival', choices=['poisson', 'periodic'], default='poisson')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.trace_dir:
        acc, pre_med, files = load_frame_trace(a.trace_dir)
        source = f'measured per-frame infer+post from {a.trace_dir} ({len(acc)} frames)'
        def cost_factory():
            return TraceCost(acc, source)
        policies = [FIFO(), EDF()]  # no measured batch costs -> no batching policy
        pre_ms = pre_med if a.pre_ms is None else a.pre_ms
    else:
        table = parse_costs(a.synthetic_batch_costs)
        source = f'SYNTHETIC batch costs {table}'
        def cost_factory():
            return CostTable(table, source, measured=False)
        policies = [FIFO(), EDF(), FixedBatch(a.batch, a.batch_wait_ms)]
        pre_ms = a.pre_ms or 0.0
    def limits_for(pol):
        return Limits(queue_capacity=a.queue_capacity,
                      max_batch=a.batch if isinstance(pol, FixedBatch) else 1,
                      drop_expired=isinstance(pol, EDF) and a.slo_ms is not None)
    rows, traces = run_grid(a.rates, policies, cost_factory, window_ms=a.window_ms, slo_ms=a.slo_ms,
                            pre_ms=pre_ms, pre_workers=a.pre_workers, limits_for=limits_for,
                            seeds=a.seeds, arrival=a.arrival)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'curves.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / 'requests.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(traces[0]))
        w.writeheader()
        w.writerows(traces)
    (out / 'run_metadata.json').write_text(json.dumps(dict(
        schema='scheduling-replay/1', cost_source=source, cost_measured=bool(a.trace_dir),
        args=vars(a), pre_ms=pre_ms, clock='simulated, ms from run start',
        simplifications=['single accelerator, batches never overlap',
                         'pre-processing is a fixed cost on pre_workers CPU workers',
                         'trace service times are replayed in order and include no host-device transfer '
                         'beyond what infer_ms measured',
                         'no real CUDA concurrency, memory or energy is modelled']), indent=2) + '\n')
    plot(rows, out / 'curves.png')
    print(json.dumps(dict(rows=len(rows), requests=len(traces), cost_source=source), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
