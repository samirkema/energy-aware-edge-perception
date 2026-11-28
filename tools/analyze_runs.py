"""Validate, deduplicate and summarise benchmark CSVs (CPU only, no CUDA imports).

Supported inputs (schema detected from the header):
  video        run, frames, runtime_seconds, processing_fps, output_dir
               (the laptop's agibot_*_square640.csv; workload = file name)
  perf         evaluation/run.py perf -> perf_summary.csv
  pose_perf    evaluation/run.py pose-perf -> pose_perf_summary.csv
  stream       evaluation/run.py stream -> stream_summary.csv
  accuracy     accuracy_summary.csv / pose_accuracy_summary.csv (one row per evaluation)

Rules
  * The unit of analysis is the RUN. Statistics are over runs, never over pooled frames.
    The interval is a 95 % Student-t interval of the mean over runs (n-1 dof); with one
    run it is missing.
  * The same run found in several files (e.g. Colab's all-sessions/ and session-*/) is kept
    once. If two copies of one run ID differ in any value, validation FAILS.
  * Runs are only grouped with runs of the same configuration AND timing scope AND
    device/power mode AND session (calendar day of the timestamp; Colab gives a different
    GPU each day). Nothing is averaged across groups.
  * Missing energy stays missing (NaN, never 0). Only energy_gpu_J_per_frame is reported,
    with its source; energy_total_J_per_frame is never presented as whole-device energy.
  * A per-run p95 (column latency_p95_ms) is summarised across runs (median of per-run
    p95). A pooled p95 over all frames of all runs is reported separately, and only when the
    per-frame files reconcile with their summary rows.

Usage
  python3 tools/analyze_runs.py <csv> [<csv> ...] --per-frame-root results --out results/analysis
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMAS = {
    'video': dict(required={'run', 'frames', 'runtime_seconds', 'processing_fps'},
                  id=['workload', 'run'], group=['workload'],
                  metrics=['processing_fps'],
                  scope='wall time of the whole video run, including initialisation and saved output'),
    'perf': dict(required={'tag', 'run', 'fps', 'latency_median_ms', 'dataset', 'warmup'},
                 id=['timestamp', 'tag', 'dataset', 'sequence', 'run'],
                 group=['session', 'tag', 'dataset', 'sequence', 'resolution', 'power_mode',
                        'info_device', 'info_backend', 'frames', 'warmup'],
                 metrics=['fps', 'latency_mean_ms', 'latency_median_ms', 'latency_p95_ms',
                          'latency_p99_ms', 'energy_gpu_J_per_frame'],
                 scope='per-frame model time (pre + inference + post) after warm-up, frames preloaded in RAM'),
    'pose_perf': dict(required={'tag', 'run', 'fps', 'split', 'model_mean_ms'},
                      id=['timestamp', 'tag', 'split', 'run'],
                      group=['session', 'tag', 'split', 'samples', 'mode', 'preprocessing', 'precision',
                             'power_mode', 'frames', 'warmup'],
                      metrics=['fps', 'latency_mean_ms', 'latency_median_ms', 'latency_p95_ms',
                               'model_mean_ms', 'energy_gpu_J_per_frame', 'gpu_power_avg_W'],
                      scope='per-object F2G-Pose time after warm-up, objects preloaded'),
    'stream': dict(required={'tag', 'run', 'throughput_fps', 'pipeline'},
                   id=['timestamp', 'tag', 'pipeline', 'target_fps', 'dataset', 'sequence', 'run'],
                   group=['session', 'tag', 'pipeline', 'target_fps', 'max_inflight', 'dataset', 'sequence',
                          'resolution', 'power_mode', 'info_device'],
                   metrics=['throughput_fps', 'drop_rate', 'latency_median_ms', 'latency_p95_ms',
                            'energy_gpu_J_per_frame'],
                   scope='arrival-to-result latency of a frame stream over a fixed window'),
    'accuracy': dict(required={'tag', 'timestamp'}, id=['timestamp', 'tag'], group=None,
                     metrics=['mAP50_95', 'mAP50', 'AUC25', 'AUC50', 'AUC75',
                              'rotation_err_deg', 'translation_err_cm'],
                     scope='one evaluation per row; no repetitions'),
}
FPS_REL_TOL = 1e-3  # processing_fps vs frames/runtime_seconds (allows rounding in the CSV)


class ValidationError(ValueError):
    pass


def detect_schema(columns):
    cols = set(columns)
    if SCHEMAS['video']['required'] <= cols:
        return 'video'
    if 'mAP50_95' in cols or 'AUC50' in cols:
        return 'accuracy'
    for name in ('pose_perf', 'stream', 'perf'):
        if SCHEMAS[name]['required'] <= cols:
            return name
    raise ValidationError(f'unknown CSV schema: {sorted(cols)[:12]}...')


def load(paths):
    """Read CSVs, tag each row with its schema and source, return {schema: DataFrame}."""
    frames = {}
    for p in map(Path, paths):
        df = pd.read_csv(p)
        if df.empty:
            continue
        schema = detect_schema(df.columns)
        df.insert(0, 'source', str(p))
        if schema == 'video':
            df.insert(1, 'workload', p.stem)
        if 'timestamp' in df.columns:
            df['session'] = df['timestamp'].astype(str).str[:10]
        frames.setdefault(schema, []).append(df)
    return {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}


def _id_cols(schema, df):
    return [c for c in SCHEMAS[schema]['id'] if c in df.columns]


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    try:
        return a == b or (np.isfinite(float(a)) and math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0))
    except (TypeError, ValueError):
        return False


def deduplicate(schema, df):
    """Keep one row per run ID; identical copies merge, conflicting copies raise."""
    ids = _id_cols(schema, df)
    value_cols = [c for c in df.columns if c not in ('source', 'output_dir')]
    keep, report = [], []
    for key, g in df.groupby(ids, dropna=False, sort=True):
        first = g.iloc[0]
        for _, other in g.iloc[1:].iterrows():
            diff = [c for c in value_cols if not _same(first[c], other[c])]
            if diff:
                raise ValidationError(
                    f'{schema}: run {dict(zip(ids, key if isinstance(key, tuple) else (key,)))} has '
                    f'conflicting copies in {first["source"]} and {other["source"]} (columns {diff[:5]})')
        row = first.copy()
        row['copies'] = len(g)
        row['sources'] = ';'.join(sorted(set(g['source'])))
        keep.append(row)
        if len(g) > 1:
            report.append(dict(run=dict(zip(ids, map(str, key if isinstance(key, tuple) else (key,)))),
                               copies=len(g), sources=sorted(set(g['source']))))
    out = pd.DataFrame(keep).reset_index(drop=True)
    return out, report


def check_rows(schema, df):
    """Arithmetic and sanity checks; returns a list of failures (strings)."""
    fails = []
    if schema == 'video':
        expected = df['frames'] / df['runtime_seconds']
        rel = (df['processing_fps'] - expected).abs() / expected
        for i in np.nonzero((rel > FPS_REL_TOL).to_numpy())[0]:
            r = df.iloc[i]
            fails.append(f'video {r["workload"]} run {r["run"]}: processing_fps {r["processing_fps"]} '
                         f'!= frames/runtime {expected.iloc[i]:.6g}')
        if (df['frames'] <= 0).any() or (df['runtime_seconds'] <= 0).any():
            fails.append('video: non-positive frames or runtime')
    if schema in ('perf', 'pose_perf', 'stream'):
        for a, b in (('latency_median_ms', 'latency_p95_ms'), ('latency_p95_ms', 'latency_p99_ms')):
            if a in df and b in df:
                bad = df[a] > df[b] + 1e-9
                for _, r in df[bad].iterrows():
                    fails.append(f'{schema} {r["tag"]} run {r["run"]}: {a} > {b}')
        rate = 'fps' if 'fps' in df else 'throughput_fps'
        if (df[rate] <= 0).any():
            fails.append(f'{schema}: non-positive {rate}')
    return fails


def t_interval(values):
    v = np.asarray(values, float)
    n = len(v)
    if n < 2:
        return math.nan, math.nan
    from scipy import stats
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return float(v.mean() - half), float(v.mean() + half)


def summarise(schema, df):
    spec = SCHEMAS[schema]
    rows = []
    if spec['group'] is None:  # accuracy: one row per evaluation, no statistics
        for _, r in df.iterrows():
            for m in spec['metrics']:
                if m in df.columns and pd.notna(r[m]):
                    rows.append(dict(schema=schema, group=json.dumps({k: str(r[k]) for k in ('tag', 'dataset', 'split', 'protocol') if k in df.columns}),
                                     metric=m, n_runs=1, n_available=1, median=float(r[m]), mean=float(r[m]),
                                     std=math.nan, ci95_low=math.nan, ci95_high=math.nan,
                                     min=float(r[m]), max=float(r[m]), scope=spec['scope'],
                                     interval='none (single evaluation)', energy_source=''))
        return rows
    gcols = [c for c in spec['group'] if c in df.columns]
    for key, g in df.groupby(gcols, dropna=False, sort=True):
        group = dict(zip(gcols, map(str, key if isinstance(key, tuple) else (key,))))
        for m in spec['metrics']:
            if m not in g.columns:
                continue
            v = g[m].astype(float)
            ok = v.dropna()
            lo, hi = t_interval(ok) if len(ok) else (math.nan, math.nan)
            source = ''
            if m.startswith('energy'):
                source = ';'.join(sorted(set(g['gpu_energy_source'].dropna().astype(str)))) \
                    if 'gpu_energy_source' in g else 'unknown'
            rows.append(dict(
                schema=schema, group=json.dumps(group), metric=m, n_runs=len(v), n_available=len(ok),
                median=float(ok.median()) if len(ok) else math.nan,
                mean=float(ok.mean()) if len(ok) else math.nan,
                std=float(ok.std(ddof=1)) if len(ok) > 1 else math.nan,
                ci95_low=lo, ci95_high=hi,
                min=float(ok.min()) if len(ok) else math.nan, max=float(ok.max()) if len(ok) else math.nan,
                scope=spec['scope'] + ('; per-run p95, summarised across runs' if m == 'latency_p95_ms' else ''),
                interval='95% Student-t interval of the mean over runs (n-1 dof)' if len(ok) > 1 else 'n<2: none',
                energy_source=source))
    return rows


def pooled_latency(df, root):
    """Pooled p95 over per-frame files that reconcile with their summary rows (perf schema).

    Per-frame files are overwritten by later runs of the same tag/dataset, so a file is used
    only if its row count, mean and p95 match the summary row exactly (within 1e-6 ms).
    """
    rows, checks = [], []
    for key, g in df.groupby(['tag', 'dataset', 'session', 'power_mode'], sort=True):
        frames, used = [], 0
        for _, r in g.iterrows():
            f = Path(root) / 'perf' / r['tag'] / r['dataset'] / f'run_{int(r["run"]):02d}.csv'
            if not f.exists():
                checks.append(dict(file=str(f), status='missing'))
                continue
            w = pd.read_csv(f)['wall_ms'].to_numpy(float)
            ok = (len(w) == int(r['frames']) and abs(w.mean() - r['latency_mean_ms']) < 1e-6
                  and abs(np.percentile(w, 95) - r['latency_p95_ms']) < 1e-6)
            checks.append(dict(file=str(f), run=int(r['run']), timestamp=r['timestamp'],
                               status='reconciled' if ok else 'does not match summary row (overwritten?)'))
            if ok:
                frames.append(w)
                used += 1
        if used:
            allw = np.concatenate(frames)
            rows.append(dict(schema='perf', group=json.dumps(dict(zip(['tag', 'dataset', 'session', 'power_mode'], key))),
                             metric='latency_p95_ms_pooled', n_runs=used, n_available=len(allw),
                             median=float(np.percentile(allw, 95)), mean=math.nan, std=math.nan,
                             ci95_low=math.nan, ci95_high=math.nan, min=math.nan, max=math.nan,
                             scope='p95 over ALL frames of the reconciled runs pooled; frames are not independent',
                             interval='none (pooled frames are not independent samples)', energy_source=''))
    return rows, checks


def figures(runs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    made = []
    for schema, metric in (('video', 'processing_fps'), ('perf', 'fps'), ('pose_perf', 'fps'),
                           ('stream', 'throughput_fps')):
        if schema not in runs:
            continue
        df = runs[schema]
        gcols = [c for c in SCHEMAS[schema]['group'] if c in df.columns and df[c].nunique(dropna=False) > 1] \
            or [SCHEMAS[schema]['group'][0]]
        groups = list(df.groupby(gcols, dropna=False, sort=True))
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(groups)), 4.2))
        for x, (key, g) in enumerate(groups):
            v = g[metric].astype(float).dropna().to_numpy()
            ax.scatter(np.full(len(v), x) + np.linspace(-0.12, 0.12, len(v)), v, s=14, color='#4a6fa5', zorder=3)
            lo, hi = t_interval(v)
            ax.hlines(np.median(v), x - 0.3, x + 0.3, color='#c0392b', lw=2, zorder=4)
            if not math.isnan(lo):
                ax.errorbar(x + 0.34, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], fmt='o', ms=3,
                            color='#333', capsize=3)
        keys = [tuple(map(str, key if isinstance(key, tuple) else (key,))) for key, _ in groups]
        # Strip each column's common prefix (e.g. 'f2g-pose-pytorch-') so labels stay short.
        cols = list(zip(*keys))
        short = []
        for name, col in zip(gcols, cols):
            if name == 'session':
                short.append(list(col))
                continue
            pre = col[0]
            for c in col[1:]:
                while not c.startswith(pre):
                    pre = pre[:-1]
            pre = pre[:pre.rfind('-') + 1] if len(set(col)) > 1 else ''
            short.append([c[len(pre):] or c for c in col])
        labels = ['\n'.join(parts) for parts in zip(*short)]
        ax.set_xticks(range(len(groups)), labels, fontsize=7)
        if gcols:
            ax.set_xlabel(' / '.join(gcols), fontsize=8)
        ax.set_ylabel(metric)
        ax.set_title(f'{schema}: every run (dots), median (red), mean ± 95 % t-interval (black)', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        fig.tight_layout()
        p = Path(out) / f'{schema}_{metric}.png'
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(str(p))
    return made


def analyze(paths, out, per_frame_root=None, make_figures=True):
    data = load(paths)
    runs, rows, dedup, failures, recon = {}, [], {}, [], []
    for schema, df in data.items():
        df, dedup[schema] = deduplicate(schema, df)
        failures += check_rows(schema, df)
        runs[schema] = df
    if failures:
        raise ValidationError('; '.join(failures))
    for schema, df in runs.items():
        rows += summarise(schema, df)
    if per_frame_root and 'perf' in runs:
        pooled, recon = pooled_latency(runs['perf'], per_frame_root)
        rows += pooled
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / 'summary.csv', index=False)
    pd.concat([d.assign(schema=s) for s, d in runs.items()], ignore_index=True).to_csv(out / 'runs.csv', index=False)
    validation = dict(inputs=[str(p) for p in paths],
                      rows_in={s: int(len(d)) for s, d in data.items()},
                      runs_after_dedup={s: int(len(d)) for s, d in runs.items()},
                      duplicates_merged=dedup, arithmetic_checks='passed', per_frame_reconciliation=recon)
    (out / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    figs = figures(runs, out) if make_figures else []
    return summary, validation, figs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-frame-root', help='folder holding perf/<tag>/<dataset>/run_XX.csv')
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args(argv)
    try:
        summary, validation, figs = analyze(a.csv, a.out, a.per_frame_root, not a.no_figures)
    except ValidationError as exc:
        print(f'VALIDATION FAILED: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(dict(rows_in=validation['rows_in'], runs_after_dedup=validation['runs_after_dedup'],
                          figures=figs), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
