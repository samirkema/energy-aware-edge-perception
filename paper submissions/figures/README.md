# Figures for the paper

Copied from `results yolo/figures/` (raw results are local only and gitignored).
Use the `.pdf` or `.svg` in the paper, the `.png` in the Word parts.

| Figure | Files | Where it is used in `parts/` |
|---|---|---|
| **Y1** — YOLO11n speed (FPS, 5 runs) and COCO mAP, 4 configurations, RTX 5060 Laptop GPU | `yolo/speed_accuracy_v1.{png,pdf,svg}`, data `yolo/speed_accuracy_v1_data.csv` | Part 5, section 5.2b (embedded, with its table) and the Figures list; Part 1, "Figures and tables" (candidate teaser) |
| **Y2** — YOLO11n GPU energy per frame, NVML counter vs power × window (**preliminary, not validated**) | `yolo/energy_usage_v1.{png,pdf,svg}`, data `yolo/energy_usage_v1_runs.csv`, `yolo/energy_usage_v1_summary.csv` | Part 5, section 5.2b (embedded) and the Figures list; discussed in Part 6 (energy counter limitation) |

Also copied: `yolo/performance_comparison.csv` (speed, latency, stage times, power per configuration) and
`yolo/accuracy_summary.csv` (COCO metrics), the sources of the tables in Part 5 (5.1 and 5.2b) and Part 3.
