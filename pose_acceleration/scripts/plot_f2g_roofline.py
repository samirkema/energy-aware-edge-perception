"""Roofline figure for F2G-Pose on the RTX 5060 Laptop GPU (CPU only, reads saved results).

Work (FLOPs, parameter and boundary-activation bytes) and ceilings: roofline-*/roofline_inputs.json.
Times: four-way batch-1 component profile (radio-moe-ab-20261203-155406-856254026, per object),
whole-frame component profile per RADIO precision (precision-profile-20261204-224718-826973206,
per frame), sparse MoE (gpu-headroom-20261209-205147-303594257, P1, per frame).
Bytes are a lower bound (parameters read once per call + boundary activations), so arithmetic
intensity is an upper bound. FLOPs count GEMM/conv/attention only.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import re

SURFACE, INK, INK2, GRID = '#ffffff', '#191919', '#666666', '#e6e6e6'
FAMILY = {  # validated categorical slots 1-3 (light); markers give redundant encoding
    'RADIO backbone': ('#257de0', 'o'),
    'MoE': ('#f47230', 's'),
    'DGCNN / Transformer': ('#00b894', '^'),
    'Whole model': (INK, 'D'),
}


def four_way(path):
    text = (path / 'summary.txt').read_text()
    rows = {}
    for variant in ('original', 'moe', 'radio', 'both'):
        m = re.search(rf'^{variant}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', text, re.M)
        rows[variant] = dict(prediction=float(m[1]), radio=float(m[2]), moe=float(m[3]))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    results = Path(__file__).resolve().parents[1] / 'f2g-profile-results'
    parser.add_argument('--roofline', type=Path, required=True)
    parser.add_argument('--four-way', type=Path, default=results / 'radio-moe-ab-20261203-155406-856254026')
    parser.add_argument('--precision-profile', type=Path, default=results / 'precision-profile-20261204-224718-826973206')
    parser.add_argument('--headroom', type=Path, default=results / 'gpu-headroom-20261209-205147-303594257')
    parser.add_argument('--fp16-roof-run', type=Path, default=results / 'graphs-roof-20261210-151338-421771036',
                        help='Re-measured FP16 roof (cuBLAS with FP16 accumulation, sustained); replaces the FP32-accumulate line')
    args = parser.parse_args()
    inputs = json.loads((args.roofline / 'roofline_inputs.json').read_text())
    if inputs['status'] != 'COMPLETE':
        raise ValueError('Roofline inputs incomplete')
    c, ceil, opf = inputs['components'], dict(inputs['ceilings']), inputs['objects_per_frame']
    fp16_label = 'FP16 GEMM (FP32 acc.)'
    roof_file = args.fp16_roof_run / 'summary.json'
    if roof_file.exists():
        roof = json.loads(roof_file.read_text()).get('fp16_roof', {})
        acc16 = [v['sustained_tflops'] for k, v in roof.items() if k.startswith('fp16_accumulate/square')]
        if acc16:
            ceil['fp16_tensor_gemm_tflops'], fp16_label = max(acc16), 'FP16 GEMM (FP16 acc.)'
    b1 = four_way(args.four_way)
    frame = json.loads((args.precision_profile / 'summary.json').read_text())['engines']
    sparse_ms = json.loads((args.headroom / 'summary.json').read_text())['P1_moe']['ms_per_frame_median']['sparse']

    def point(label, family, comp, ms_per_object, batch, weight_scale=1.0, flops=None, note=''):
        work = flops if flops is not None else c[comp]['flops_per_object']
        weights = c[comp]['param_bytes_per_call'] * weight_scale / batch
        traffic = weights + c[comp]['activation_bytes_per_object']
        return dict(label=label, family=family, gflop_per_object=work / 1e9, ms_per_object=ms_per_object,
                    batch=batch, min_bytes_per_object=traffic, intensity=work / traffic,
                    tflops=work / (ms_per_object * 1e-3) / 1e12, note=note)

    mixed = frame['mixed']['per_frame_ms']
    fp16_share = 0.5  # FP16 weights in the mixed engine (72 FP32-pinned normalization layers are negligible)
    radio_w, model_w = c['radio']['param_bytes_per_call'], c['model']['param_bytes_per_call']
    points = [
        point('PyTorch FP32, batch 1', 'RADIO backbone', 'radio', b1['original']['radio'], 1),
        point('TensorRT FP32, batch 1', 'RADIO backbone', 'radio', b1['radio']['radio'], 1),
        point('TensorRT FP32, frame', 'RADIO backbone', 'radio', frame['fp32']['per_frame_ms']['radio'] / opf, opf),
        point('TensorRT mixed, frame', 'RADIO backbone', 'radio', mixed['radio'] / opf, opf, weight_scale=fp16_share),
        point('original loop', 'MoE', 'moe_dense', b1['original']['moe'], 1),
        point('batched, batch 1', 'MoE', 'moe_dense', b1['moe']['moe'], 1),
        point('batched, frame', 'MoE', 'moe_dense', mixed['moe'] / opf, opf),
        point('sparse top-2, frame', 'MoE', 'moe_sparse', sparse_ms / opf, opf, note='executed FLOPs (1/4 of dense)'),
        point('DGCNN, frame', 'DGCNN / Transformer', 'dgcnn', mixed['dgcnn'] / opf, opf),
        point('Transformer excl. MoE, frame', 'DGCNN / Transformer', 'transformer_excl_moe', mixed['transformer_excl_moe'] / opf, opf),
        point('Model: original', 'Whole model', 'model', b1['original']['prediction'], 1),
        point('Model: final (mixed, frame)', 'Whole model', 'model', mixed['model'] / opf, opf,
              weight_scale=(model_w - fp16_share * radio_w) / model_w),
    ]
    out = args.roofline
    with (out / 'roofline_points.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    for p in points:
        print(f"{p['family']:20} {p['label']:30} {p['intensity']:8.0f} FLOP/B {p['tflops']:7.2f} TFLOP/s")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7, 'font.family': 'sans-serif', 'axes.edgecolor': INK2,
                         'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
    fig, ax = plt.subplots(figsize=(3.4, 2.9), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    xs = [10, 6000]
    bw = ceil['dram_copy_gbs'] * 1e9
    for value, name in ((ceil['fp16_tensor_gemm_tflops'], fp16_label), (ceil['fp32_gemm_tflops'], 'FP32 GEMM')):
        ridge = value * 1e12 / bw
        ax.plot([xs[0], ridge, xs[1]], [bw * xs[0] / 1e12, value, value], color=INK2, lw=1.0, zorder=1)
        above = True  # both roof labels above their line; the mixed RADIO label sits below its point
        ax.text(ridge * (2.0 if above else 1.3), value * (1.1 if above else 0.9), f'{name} roof {value:.1f}',
                ha='left', va='bottom' if above else 'top',
                color=INK2, fontsize=5.5)
    offsets = {  # label placement (points), chosen after rendering to avoid collisions
        'PyTorch FP32, batch 1': (5, -6, 'left'), 'TensorRT FP32, batch 1': (-6, 0, 'right'),
        'TensorRT FP32, frame': (5, -9, 'left'), 'TensorRT mixed, frame': (-6, -7, 'right'),
        'original loop': (6, -2, 'left'), 'batched, batch 1': (-6, 0, 'right'), 'batched, frame': (5, 3, 'left'),
        'sparse top-2, frame': (6, -3, 'left'), 'DGCNN, frame': (6, -5, 'left'),
        'Transformer excl. MoE, frame': (6, 1, 'left'), 'Model: original': (-6, 0, 'right'),
        'Model: final (mixed, frame)': (-6, 0, 'right'),
    }
    for family, (color, marker) in FAMILY.items():
        mine = [p for p in points if p['family'] == family]
        if family != 'DGCNN / Transformer':  # optimization path, in order
            ax.plot([p['intensity'] for p in mine], [p['tflops'] for p in mine], color=color, lw=0.8, alpha=0.55, zorder=2)
        ax.scatter([p['intensity'] for p in mine], [p['tflops'] for p in mine], s=22, marker=marker, color=color,
                   edgecolors=SURFACE, linewidths=0.8, zorder=3, label=family)
        for p in mine:
            dx, dy, ha = offsets[p['label']]
            ax.annotate(p['label'], (p['intensity'], p['tflops']), xytext=(dx, dy), textcoords='offset points',
                        ha=ha, va='center', fontsize=5.5, color=INK, zorder=4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(*xs)
    ax.set_ylim(0.5, 120)
    # DRAM label along the slope, angle taken from the rendered data transform
    x0, x1 = 14, 28
    (u0, v0), (u1, v1) = ax.transData.transform([(x0, bw * x0 / 1e12), (x1, bw * x1 / 1e12)])
    import math
    ax.text(x0, bw * x0 / 1e12 * 1.25, f'DRAM {ceil["dram_copy_gbs"]:.0f} GB/s', color=INK2, fontsize=5.5,
            rotation=math.degrees(math.atan2(v1 - v0, u1 - u0)), rotation_mode='anchor', ha='left', va='bottom')
    ax.set_xlabel('Arithmetic intensity (FLOP/byte, upper bound)')
    ax.set_ylabel('Achieved TFLOP/s')
    ax.grid(True, which='major', color=GRID, lw=0.5, zorder=0)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(loc='upper left', frameon=False, fontsize=6, handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'roofline.{ext}', facecolor=SURFACE)
    print('Saved', out / 'roofline.pdf')


if __name__ == '__main__':
    main()
