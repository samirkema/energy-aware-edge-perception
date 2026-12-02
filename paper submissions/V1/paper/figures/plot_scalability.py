"""Fig. 3: scalability of object-level data parallelism (run after the batching experiment).

Usage:  python3 plot_scalability.py scalability.csv
Expected CSV columns (one row per variant and batch size, means over runs):
  variant, batch, objects_per_s, latency_ms_per_frame, J_per_object
Writes fig3_scalability.pdf next to this script.
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = ["#257de0", "#f47230", "#00b894"]  # fixed categorical order
GRID, INK2 = "#e3e3e3", "#666666"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})

rows = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    rows[r["variant"]].append(r)

panels = [("objects_per_s", "Objects / s"), ("latency_ms_per_frame", "Latency per frame (ms)"),
          ("J_per_object", "GPU energy (J / object)")]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9))
for ax, (col, lab) in zip(axes, panels):
    for c, (variant, rs) in zip(COLORS, rows.items()):
        rs = sorted(rs, key=lambda r: int(r["batch"]))
        ax.plot([int(r["batch"]) for r in rs], [float(r[col]) for r in rs], "-o", color=c, lw=2, ms=4,
                mec="white", label=variant)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("Objects per batch")
    ax.set_ylabel(lab)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig3_scalability.pdf"), bbox_inches="tight")
