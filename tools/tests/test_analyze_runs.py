"""Fixture tests for tools/analyze_runs.py. Run: python3 -m pytest tools/tests -q"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_runs as ar  # noqa: E402

VIDEO_COLS = 'run,frames,runtime_seconds,processing_fps,output_dir\n'


def video_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(VIDEO_COLS + ''.join(
        f'{r},{f},{t},{f / t if fps is None else fps},out/{path.stem}/run_{r}\n' for r, f, t, fps in rows))
    return path


def perf_row(run, fps, ts='2026-11-21T10:00:0{}', tag='m', energy='nan', **kw):
    base = dict(timestamp=ts.format(run), tag=tag, dataset='visdrone', sequence='s', resolution='640x640',
                power_mode='laptop-ac', run=run, frames=4, warmup=1, latency_mean_ms=10.0,
                latency_median_ms=9.0, latency_p95_ms=12.0, latency_p99_ms=13.0, fps=fps,
                energy_gpu_J_per_frame=energy, info_device='cuda', info_backend='tensorrt')
    base.update(kw)
    return base


def test_reproduces_medians_and_merges_identical_export_copies(tmp_path):
    rows = {'agibot_pytorch_square640': [(1, 2313, 26.0, None), (2, 2313, 25.9, None), (3, 2313, 26.2, None)],
            'agibot_trt_fp16_square640': [(1, 2313, 10.0, None), (2, 2313, 10.1, None), (3, 2313, 9.9, None)]}
    paths = [video_csv(tmp_path / 'export-a' / f'{k}.csv', v) for k, v in rows.items()]
    paths.append(video_csv(tmp_path / 'export-b' / 'agibot_pytorch_square640.csv', rows['agibot_pytorch_square640']))
    summary, validation, _ = ar.analyze(paths, tmp_path / 'out', make_figures=False)
    assert validation['rows_in']['video'] == 9 and validation['runs_after_dedup']['video'] == 6
    s = summary.set_index(summary['group'].map(lambda g: json.loads(g)['workload']))
    assert s.loc['agibot_pytorch_square640', 'median'] == pytest.approx(2313 / 26.0)
    assert s.loc['agibot_trt_fp16_square640', 'median'] == pytest.approx(2313 / 10.0)
    assert (s['n_runs'] == 3).all()


def test_conflicting_duplicate_fails(tmp_path):
    a = video_csv(tmp_path / 'a' / 'agibot_x.csv', [(1, 2313, 26.0, None)])
    b = video_csv(tmp_path / 'b' / 'agibot_x.csv', [(1, 2313, 27.0, None)])
    with pytest.raises(ar.ValidationError, match='conflicting copies'):
        ar.analyze([a, b], tmp_path / 'out', make_figures=False)


def test_fps_must_equal_frames_over_runtime(tmp_path):
    a = video_csv(tmp_path / 'agibot_x.csv', [(1, 2313, 26.0, 95.0)])
    with pytest.raises(ar.ValidationError, match='frames/runtime'):
        ar.analyze([a], tmp_path / 'out', make_figures=False)


def test_rounded_fps_is_accepted(tmp_path):
    a = video_csv(tmp_path / 'agibot_x.csv', [(1, 2313, 26.0, round(2313 / 26.0, 2))])
    ar.analyze([a], tmp_path / 'out', make_figures=False)


def test_interval_is_t_over_runs_not_frames(tmp_path):
    fps = [60.0, 62.0, 64.0, 66.0]
    p = tmp_path / 'perf_summary.csv'
    pd.DataFrame([perf_row(i + 1, f) for i, f in enumerate(fps)]).to_csv(p, index=False)
    summary, _, _ = ar.analyze([p], tmp_path / 'out', make_figures=False)
    r = summary[summary.metric == 'fps'].iloc[0]
    half = stats.t.ppf(0.975, 3) * np.std(fps, ddof=1) / 2
    assert r['n_runs'] == 4 and r['median'] == 63.0
    assert (r['ci95_low'], r['ci95_high']) == pytest.approx((63 - half, 63 + half))


def test_single_run_has_no_interval(tmp_path):
    p = tmp_path / 'perf_summary.csv'
    pd.DataFrame([perf_row(1, 60.0)]).to_csv(p, index=False)
    summary, _, _ = ar.analyze([p], tmp_path / 'out', make_figures=False)
    assert math.isnan(summary[summary.metric == 'fps'].iloc[0]['ci95_low'])


def test_missing_energy_stays_missing_and_groups_never_mix(tmp_path):
    p = tmp_path / 'perf_summary.csv'
    rows = [perf_row(1, 60.0), perf_row(2, 61.0),
            perf_row(1, 90.0, ts='2026-11-22T10:00:0{}', energy=2.0, gpu_energy_source='nvml_counter'),
            perf_row(1, 70.0, ts='2026-11-21T11:00:0{}', power_mode='laptop-battery')]
    pd.DataFrame(rows).to_csv(p, index=False)
    summary, _, _ = ar.analyze([p], tmp_path / 'out', make_figures=False)
    fps = summary[summary.metric == 'fps']
    assert len(fps) == 3  # session and power mode split the groups
    e = summary[summary.metric == 'energy_gpu_J_per_frame']
    first = e[e.group.str.contains('2026-11-21') & e.group.str.contains('laptop-ac')].iloc[0]
    assert first['n_available'] == 0 and math.isnan(first['median'])
    assert 'energy_total_J_per_frame' not in set(summary.metric)


def test_latency_ordering_is_checked(tmp_path):
    p = tmp_path / 'perf_summary.csv'
    pd.DataFrame([perf_row(1, 60.0, latency_median_ms=20.0)]).to_csv(p, index=False)
    with pytest.raises(ar.ValidationError, match='latency_median_ms > latency_p95_ms'):
        ar.analyze([p], tmp_path / 'out', make_figures=False)


def test_pooled_p95_only_from_reconciled_per_frame_files(tmp_path):
    root = tmp_path / 'results'
    d = root / 'perf' / 'm' / 'visdrone'
    d.mkdir(parents=True)
    w1, w2 = np.array([10.0, 11, 12, 40]), np.array([9.0, 10, 11, 12])
    rows = []
    for run, w in ((1, w1), (2, w2)):
        pd.DataFrame(dict(frame=range(4), wall_ms=w)).to_csv(d / f'run_{run:02d}.csv', index=False)
        rows.append(perf_row(run, 60.0, latency_mean_ms=w.mean(), latency_median_ms=np.median(w),
                             latency_p95_ms=np.percentile(w, 95), latency_p99_ms=np.percentile(w, 99)))
    rows[1]['latency_mean_ms'] += 1  # run 2's file no longer matches its row (overwritten)
    p = root / 'perf_summary.csv'
    pd.DataFrame(rows).to_csv(p, index=False)
    summary, validation, _ = ar.analyze([p], tmp_path / 'out', per_frame_root=root, make_figures=False)
    pooled = summary[summary.metric == 'latency_p95_ms_pooled'].iloc[0]
    assert pooled['n_runs'] == 1 and pooled['median'] == pytest.approx(np.percentile(w1, 95))
    status = [c['status'] for c in validation['per_frame_reconciliation']]
    assert status[0] == 'reconciled' and status[1].startswith('does not match')
    per_run = summary[summary.metric == 'latency_p95_ms'].iloc[0]
    assert per_run['median'] == pytest.approx(np.median([np.percentile(w1, 95), np.percentile(w2, 95)]))


def test_unknown_schema_is_rejected(tmp_path):
    p = tmp_path / 'x.csv'
    p.write_text('a,b\n1,2\n')
    with pytest.raises(ar.ValidationError, match='unknown CSV schema'):
        ar.analyze([p], tmp_path / 'out', make_figures=False)


def test_module_does_not_import_cuda_stack():
    src = (Path(ar.__file__)).read_text()
    for name in ('torch', 'tensorrt', 'pycuda', 'evaluation.bench', 'ultralytics'):
        assert f'import {name}' not in src
