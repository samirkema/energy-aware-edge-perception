# YOLO11n detector on the RTX 5060 (Table 7, Appendix B)

YOLO11n, 640×640 input, batch 1, five runs per configuration, RTX 5060 Laptop GPU.

| File | Content |
|---|---|
| `performance_comparison.csv` | FPS, latency, stage times and power per configuration |
| `accuracy_summary.csv` | COCO val2017 accuracy (5,000 images) |
| `speed_accuracy_v1.{png,pdf,svg}`, `speed_accuracy_v1_data.csv` | Speed and accuracy figure, and its data |
| `energy_usage_v1.{png,pdf,svg}`, `energy_usage_v1_runs.csv`, `energy_usage_v1_summary.csv` | GPU energy per frame: figure, per-run data, summary |

**Energy:** use only the `approximate_power_*` columns (mean GPU power × time), which the paper reports. The `counter_*` columns come from the NVML energy counter, which returns impossible values under WSL2; they are kept only to show why it was excluded.

The raw runs (about 300 MB: COCO predictions, engines, traces) are not in this repository.
