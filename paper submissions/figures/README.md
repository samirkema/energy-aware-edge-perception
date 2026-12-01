# Figures for the paper

Copied from `results yolo/figures/` (raw results are local only and gitignored).
Use the `.pdf` or `.svg` in the paper, the `.png` in the Word parts.

The "Where it is used" column refers to `V0/parts/` (the Word parts of V0) and to the new version in `V1/`.

| Figure | Files | Where it is used |
|---|---|---|
| **Y1** — YOLO11n speed (FPS, 5 runs) and COCO mAP, 4 configurations, RTX 5060 Laptop GPU | `yolo/speed_accuracy_v1.{png,pdf,svg}`, data `yolo/speed_accuracy_v1_data.csv` | Part 5, section 5.2b (embedded, with its table) and the Figures list; Part 1, "Figures and tables" (candidate teaser) |
| **Y2** — YOLO11n GPU energy per frame. **Panel B (mean power × time) is the energy result of V1** (checked coherent on 2026-12-01: −68 % for TensorRT FP16, p = 6·10⁻⁶); panel A (NVML counter) is unusable and only shows why | `yolo/energy_usage_v1.{png,pdf,svg}`, data `yolo/energy_usage_v1_runs.csv`, `yolo/energy_usage_v1_summary.csv` | V0: Part 5, section 5.2b and Part 6. V1: energy results |

Also copied: `yolo/performance_comparison.csv` (speed, latency, stage times, power per configuration) and
`yolo/accuracy_summary.csv` (COCO metrics), the sources of the tables in Part 5 (5.1 and 5.2b) and Part 3.
