import csv
import json
import math
import statistics

from .common import TAGS, write_csv

LABELS = ['PyTorch\nFP32', 'PyTorch\nFP16', 'TensorRT\nFP16', 'TensorRT\nINT8']
COLORS = ['#426A9B', '#8BA8CA', '#178476', '#D08A37']


def aggregate(values):
    valid = [v for v in values if v is not None and math.isfinite(v)]
    if len(valid) != len(values):
        return {'mean': None, 'sd': None, 'valid_runs': len(valid)}
    return {'mean': statistics.mean(valid), 'sd': statistics.stdev(valid) if len(valid) > 1 else None,
            'valid_runs': len(valid)}


def report(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    protocol = json.loads((run/'protocol.json').read_text())
    expected = protocol['runs']
    with (run/'accuracy_summary.csv').open(newline='') as f:
        accuracy_rows = list(csv.DictReader(f))
    if len(accuracy_rows) != 4 or {r['tag'] for r in accuracy_rows} != set(TAGS):
        raise ValueError('Expected exactly one accuracy result for each configuration')
    accuracy = {r['tag']: r for r in accuracy_rows}
    expected_images = 20 if protocol['smoke'] else 5000
    if any(int(r['n_images']) != expected_images for r in accuracy_rows):
        raise ValueError('Accuracy image counts do not match the protocol')
    groups, summaries = [], []
    for tag in TAGS:
        rows = [json.loads((run/f'repeat-{i}'/tag/'result.json').read_text()) for i in range(1, expected+1)]
        if any(r['tag'] != tag or r['repeat'] != i or not r['clock_consistent'] for i, r in enumerate(rows, 1)):
            raise ValueError('Run identity or clock validation failed; do not plot as valid performance')
        groups.append(rows)
        summary = {'tag': tag, 'runs': expected, 'map50_95_percent': 100*float(accuracy[tag]['mAP50_95'])}
        for metric in ('fps', 'latency_mean_ms', 'latency_p95_ms', 'energy_gpu_J_per_frame'):
            for key, value in aggregate([r[metric] for r in rows]).items():
                summary[metric+'_'+key] = value
        summaries.append(summary)
    write_csv(run/'summary.csv', summaries)
    figdir = run/'figures'
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'none',
                         'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.subplots_adjust(left=.06, right=.98, top=.76, bottom=.28, wspace=.36)
    title = 'SMOKE TEST ONLY' if protocol['smoke'] else 'YOLO11n benchmark'
    fig.text(.06, .93, title + ' — ' + protocol['label'], fontsize=21, weight='bold')
    fig.text(.06, .87, '640 × 640, batch 1; mean ± sample SD across separate processes', color='#536273')
    metrics = [('fps', 'FPS'), (None, 'COCO mAP50–95 (%)'), ('energy_gpu_J_per_frame', 'GPU J/frame')]
    for ax, (metric, ylabel) in zip(axes, metrics):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E2E7EC')
        ax.set_xticks(range(4), LABELS)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        top, lower = 0, 0
        for i, summary in enumerate(summaries):
            value = summary[metric+'_mean'] if metric else summary['map50_95_percent']
            sd = summary[metric+'_sd'] if metric else None
            if value is None:
                ax.text(i, .10, 'Unavailable', rotation=90, ha='center', color='#934C12',
                        transform=ax.get_xaxis_transform())
                continue
            ax.bar(i, value, color=COLORS[i], width=.6)
            if metric:
                points = [r[metric] for r in groups[i]]
                offsets = [0] if len(points) == 1 else [-.16+.32*j/(len(points)-1) for j in range(len(points))]
                ax.scatter([i+x for x in offsets], points, s=22, color='white', edgecolor='#263B50', zorder=4)
            if sd is not None:
                ax.errorbar(i, value, yerr=sd, fmt='none', capsize=5, color='#263B50', zorder=5)
            upper = max([value+(sd or 0)] + ([r[metric] for r in groups[i]] if metric else []))
            top = max(top, upper)
            lower = min(lower, value-(sd or 0))
            ax.annotate(f'{value:.3f}' if metric == 'energy_gpu_J_per_frame' else f'{value:.2f}',
                        (i, upper), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=10)
        ax.set_xlim(-.6, 3.6)
        ax.set_ylim(top=top*1.25 if top else 1)
        if lower < 0:
            ax.set_ylim(bottom=lower-top*.03)
    fig.text(.06, .16, 'Accuracy: one evaluation per configuration; no accuracy error bars. SD is not a confidence interval.', fontsize=10)
    fig.text(.06, .115, 'FPS excludes loading/decoding/saving; includes prediction and measurement overhead. Preloaded images are cycled.', fontsize=10)
    fig.text(.06, .07, 'Energy is omitted if any repeat fails telemetry checks. GPU only; internal consistency is not absolute calibration.', fontsize=10)
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(figdir/f'comparison.{ext}', dpi=200)
    plt.close(fig)
    print('Saved summary.csv and figures/comparison.{png,svg,pdf}')
