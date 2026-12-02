"""Paper V1 figures (RTX 5060 results only).

Run from this folder:  python3 make_figures.py [preview_dir]
Writes fig1_overview.pdf, fig2_stages.pdf, fig5_yolo_energy.pdf, fig6_budget.pdf.
Fig. 3 (scalability) is made by plot_scalability.py once the batching run exists.
Numbers come from the F2G_Pose_Accelerate run of 2026-12-02 20:52 (component
passes) and from results yolo/figures/energy_usage_v1_summary.csv.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = sys.argv[1] if len(sys.argv) > 1 else None

# Reference categorical palette, fixed order (dataviz skill).
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e3e3e3", "#9c9c9c"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.edgecolor": NEUTRAL,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})
COL = 3.33  # one ACM sigplan column, inches


def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".pdf"), bbox_inches="tight")
    if PREVIEW:
        fig.savefig(os.path.join(PREVIEW, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 2
def fig2():
    # ms per object, separate CUDA-event passes (Table 3)
    comp = {  # variant: (RADIO, MoE, lifting, DGCNN, transformer excl. MoE, decoders, other)
        "Original": (72.344, 17.766, 1.315, 2.790, 3.594, 0.913, 2.121),
        "Batched MoE": (72.389, 4.033, 1.321, 2.783, 2.391, 0.808, 2.248),
        "TensorRT RADIO": (31.919, 17.811, 1.402, 3.076, 3.510, 0.869, 2.271),
        "Both": (32.007, 4.220, 1.417, 3.029, 2.441, 0.852, 2.293),
    }
    e2e = {"Original": 120.751, "Batched MoE": 106.514, "TensorRT RADIO": 81.674, "Both": 67.055}
    names = list(comp)[::-1]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for i, n in enumerate(names):
        r, m, *rest = comp[n]
        segs = [(r, S1, "RADIO backbone"), (m, S2, "MoE"), (sum(rest), S3, "Other network stages")]
        left = 0
        for v, c, lab in segs:
            ax.barh(i, v, left=left, height=0.55, color=c, edgecolor="white", linewidth=1,
                    label=lab if i == 0 else None)
            left += v
        ax.plot([e2e[n]] * 2, [i - 0.36, i + 0.36], color=INK, lw=1.2)
        ax.text(e2e[n] + 2, i, f"{e2e[n]:.1f} ms total", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0, 160)
    ax.set_xlabel("Time per object (ms)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False,
              fontsize=8, handlelength=1.2, columnspacing=1.0)
    save(fig, "fig2_stages")


# ---------------------------------------------------------------- Fig. 5
def fig5():
    src = os.path.join(HERE, "..", "..", "..", "figures", "yolo", "energy_usage_v1_summary.csv")
    rows = {r["tag"]: r for r in csv.DictReader(open(src))}
    order = [("pytorch_fp32", "PyTorch\nFP32"), ("pytorch_fp16", "PyTorch\nFP16"),
             ("trt_fp16", "TensorRT\nFP16"), ("trt_int8", "TensorRT\nINT8")]
    mean = [float(rows[t]["approximate_power_J_per_frame_mean"]) for t, _ in order]
    sd = [float(rows[t]["approximate_power_J_per_frame_sample_sd"]) for t, _ in order]
    fig, ax = plt.subplots(figsize=(COL, 1.7))
    x = range(len(order))
    ax.bar(x, mean, width=0.55, color=S1, edgecolor="white")
    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.5)
    for i, (m, s) in enumerate(zip(mean, sd)):
        ax.text(i, m + s + 0.012, f"{m:.3f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(x), [lab for _, lab in order])
    ax.set_ylabel("GPU energy (J / frame)")
    ax.set_ylim(0, 0.45)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    save(fig, "fig5_yolo_energy")


# ---------------------------------------------------------------- Fig. 4
def fig4():
    src = os.path.join(HERE, "..", "..", "..", "figures", "yolo", "speed_accuracy_v1_data.csv")
    rows = {r["tag"]: r for r in csv.DictReader(open(src))}
    order = [("pytorch_fp32", "PyTorch\nFP32"), ("pytorch_fp16", "PyTorch\nFP16"),
             ("trt_fp16", "TensorRT\nFP16"), ("trt_int8", "TensorRT\nINT8")]
    fps = [float(rows[t]["fps_mean"]) for t, _ in order]
    sd = [float(rows[t]["fps_sample_sd"]) for t, _ in order]
    mAP = [float(rows[t]["map50_95_percent"]) for t, _ in order]
    x = list(range(len(order)))
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 2.9), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    a.bar(x, fps, width=0.55, color=S1, edgecolor="white")
    a.errorbar(x, fps, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.5)
    for i, (m, s) in enumerate(zip(fps, sd)):
        a.text(i, m + s + 8, f"{m:.0f}", ha="center", fontsize=8, color=INK)
    a.set_ylim(0, 380)
    a.set_ylabel("Frames per second")
    b.plot(x, mAP, "o", ms=6, color=S1, mec="white", mew=1.2)
    for i, m in enumerate(mAP):
        b.text(i, m + 0.12, f"{m:.2f}", ha="center", fontsize=8, color=INK)
    b.set_ylim(37.5, 39.3)
    b.set_xlim(-0.5, 3.5)
    b.set_ylabel("mAP@0.5:0.95 (%)")
    b.set_xticks(x, [lab for _, lab in order], fontsize=8)
    for ax in (a, b):
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    fig.align_ylabels((a, b))
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig4_yolo_speed_accuracy")


# ---------------------------------------------------------------- Fig. 6
def fig6():
    n = [i / 10 for i in range(10, 101)]
    cfg = [("Baseline (PyTorch detector, original F2G-Pose)", 9.95, 120.751, S1),
           ("Optimized (TensorRT detector, RADIO FP32, batched MoE)", 3.16, 67.055, S2)]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ax.axhline(10, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(10, 10.6, "10 Hz requirement (100 ms)", ha="right", fontsize=8, color=INK2)
    ax.axvline(4.7, color=GRID, lw=1)
    ax.text(4.8, 15.2, "ROPE average: 4.7", fontsize=8, color=INK2)
    for lab, det, f2g, c in cfg:
        fps = [1000 / (det + k * f2g) for k in n]
        ax.plot(n, fps, color=c, lw=2, label=lab)
        at = 1000 / (det + 4.7 * f2g)
        ax.plot([4.7], [at], "o", ms=5, color=c, mec="white", mew=1.2)
        dy = 0.45 if f2g < 100 else -1.2
        ax.text(4.95, at + dy, f"{at:.1f} fps", fontsize=8, color=INK)
    ax.set_xlim(1, 10)
    ax.set_ylim(0, 16)
    ax.set_xlabel("Objects per frame (sequential)")
    ax.set_ylabel("Frames per second")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, frameon=False, fontsize=8,
              handlelength=1.5)
    save(fig, "fig6_budget")


# ---------------------------------------------------------------- Fig. 1
def fig1():
    where = {"CPU": "#d9d9d9", "PyTorch (GPU)": "#cfe2f8", "TensorRT (GPU)": "#fde0cf"}
    edge = {"CPU": NEUTRAL, "PyTorch (GPU)": S1, "TensorRT (GPU)": S2}
    boxes = [
        ("RGB-D\nframe", None, ""),
        ("YOLO11n\ndetector", "TensorRT (GPU)", "FP16"),
        ("CPU pre-\nprocessing", "CPU", "k-NN filter\non GPU"),
        ("RADIO\nbackbone", "TensorRT (GPU)", "FP32"),
        ("Lifting +\nDGCNN", "PyTorch (GPU)", ""),
        ("MoE\ntransformer", "PyTorch (GPU)", "batched\nexperts"),
        ("Pose, size,\nshape heads", "PyTorch (GPU)", ""),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 1.75))
    ax.set_xlim(0, 7.0)
    ax.set_ylim(0, 1.75)
    ax.axis("off")
    w, h, gap, y0 = 0.86, 0.62, 0.135, 0.58
    xs = [0.05 + i * (w + gap) for i in range(len(boxes))]
    for x, (label, kind, note) in zip(xs, boxes):
        fc = where[kind] if kind else "white"
        ec = edge[kind] if kind else INK2
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y0 + h / 2, label, ha="center", va="center", fontsize=8, color=INK)
        if note:
            ax.text(x + w / 2, y0 - 0.1, note, ha="center", va="top", fontsize=8, color=INK2,
                    style="italic")
    for a, b in zip(xs[:-1], xs[1:]):
        ax.annotate("", xy=(b, y0 + h / 2), xytext=(a + w, y0 + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=8))
    # per-object bracket: pre-processing .. heads
    bx0, bx1, by = xs[2], xs[-1] + w, y0 + h + 0.1
    ax.plot([bx0, bx0, bx1, bx1], [by - 0.04, by, by, by - 0.04], color=INK2, lw=0.8)
    ax.text((bx0 + bx1) / 2, by + 0.05, "F2G-Pose: once per object, or once per frame with object batching",
            ha="center", va="bottom", fontsize=8, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=where[k], ec=edge[k]) for k in where]
    ax.legend(handles, list(where), loc="lower left", bbox_to_anchor=(0.0, -0.12), ncol=3,
              frameon=False, fontsize=8, handlelength=1.2)
    save(fig, "fig1_overview")


if __name__ == "__main__":
    fig1()
    fig2()
    fig4()
    fig5()
    fig6()
