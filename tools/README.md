# Result analysis (teammate 2, CPU only)

`analyze_runs.py` validates, deduplicates and summarises benchmark CSVs. It imports no CUDA, TensorRT, torch or `evaluation.bench` module.

```bash
python3 tools/analyze_runs.py results/perf_summary.csv results/stream_summary.csv results/accuracy_summary.csv \
  results/colab-tesla-t4/*/pose_*_summary.csv --per-frame-root results --out results/analysis
python3 -m pytest tools/tests -q          # 11 fixture tests
```

## Inputs and rules

| Schema | File | Run ID | Grouped by |
|---|---|---|---|
| `video` | laptop `agibot_*_square640.csv` (`run, frames, runtime_seconds, processing_fps, output_dir`) | workload (file name) + run | workload |
| `perf` | `perf_summary.csv` | timestamp, tag, dataset, sequence, run | session (day), tag, dataset, sequence, resolution, power mode, device, backend, frames, warm-up |
| `pose_perf` | `pose_perf_summary.csv` | timestamp, tag, split, run | session, tag, split, samples, mode, pre-processing, precision, power mode, frames, warm-up |
| `stream` | `stream_summary.csv` | timestamp, tag, pipeline, target fps, dataset, sequence, run | session, tag, pipeline, target fps, max in-flight, dataset, sequence, resolution, power mode, device |
| `accuracy` | `accuracy_summary.csv`, `pose_accuracy_summary.csv` | timestamp, tag | none (one evaluation per row) |

- **Duplicates:** the same run ID in several files is kept once. If copies differ in any value, validation **fails**.
- **Video check:** `processing_fps` must equal `frames / runtime_seconds`, within 0.1 % to allow rounding.
- **Unit of analysis = run:** `median`, `mean`, `std` and the **95 % Student-t interval of the mean over runs** (n−1 degrees of freedom). One run gives no interval.
- **p95:** `latency_p95_ms` is the per-run p95, summarised across runs. `latency_p95_ms_pooled` pools all frames, but only from per-frame files that **reconcile** with their summary row (same row count, mean and p95). It has no interval, because frames are not independent.
- **Energy:** missing energy stays missing (`n_available = 0`, NaN). Only `energy_gpu_J_per_frame` is reported, with `gpu_energy_source` (`nvml_power_integral` since 2026-12-01, `nvml_counter` before: never pool the two; with the integral, keep only runs whose `gpu_energy_check` is not `trace_invalid:*`). `energy_total_J_per_frame` is never reported.
- **Groups:** groups are never mixed across session, device, power mode, dataset or timing scope. Each summary row carries its `scope`.

## Outputs (`results/analysis/`)

- `summary.csv`: one row per group × metric;
- `runs.csv`: the validated runs after deduplication, with `copies` and `sources`;
- `validation.json`: input counts, merged duplicates and per-frame reconciliation;
- figures: every run as a dot, median, mean ± 95 % t-interval.

## Current results (2026-11-29)

- **Inputs:**
  - Mac perf: 12 runs, all **12 per-frame files reconcile** exactly;
  - Mac stream: 72 runs;
  - Colab F2G-Pose perf: 114 rows → **57 runs**, because `all-sessions/` duplicates the two session folders;
  - accuracy: 7 rows → 5 evaluations.
- **Colab F2G-Pose FP32 baseline:**

  | Session | fps (10 runs) | 95 % interval of the mean |
  |---|---|---|
  | 2026-11-27 | 6.01 | 5.96–6.15 |
  | 2026-11-28 | 5.67 | 5.66–5.69 |

  The two sessions are kept apart, as `results/colab-tesla-t4/README.md` requires.
- **Mac energy:** absent (`n_available = 0`), and reported as missing.

## Not done yet

The team guide's first milestone is to reproduce the laptop video medians: 89.15 (PyTorch), 230.76 (TensorRT FP16) and 185.37 (INT8) fps. That needs the `ubuntu-results-*/logs/agibot_*_square640.csv` files, which are only on the GPU owner's machine. The `video` schema is implemented and tested on fixtures. Run the command above on those files once they are copied here.
