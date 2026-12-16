# F2G-Pose RADIO + MoE benchmark

Compare original F2G-Pose, batched MoE, TensorRT RADIO, and both optimizations on the same input. This repository contains the integration code and recorded laptop results.

**Designated provisional reference: December 2, 20:52 repeat.** Original 120.75 to combined 67.06 ms/object, **1.80x** median paired speedup. Numerical checks pass; WSL clocks disagree, so timing is not final. Later 1.85x runs remain diagnostic history and do not replace this reference until A0 is resolved.

Use the living [Optimization record](optimization_record.md) to track each new optimization or rerun, preserve previous results, and record the next experiment. It includes speedups, memory costs, validation status, and an entry template.

For the next profiling experiment, see [Bottleneck analysis](bottleneck_analysis.md): current stage costs, candidate optimizations, and the detailed-profile command.

# Results

Primary platform: RTX 5060 Laptop GPU, Ubuntu/WSL2, Python 3.10.12, PyTorch 2.7.1+cu128, TensorRT 10.9.0.34. Batch 1, FP32, TF32 disabled. One ROPE object; three sampling seeds for output checks; four balanced timing rounds, 30 warmups and 100 predictions per variant per round.

| Variant | Mean ms/object | Median paired speedup vs original |
|---|---:|---:|
| Original | 120.751 | 1.000x |
| Batched MoE | 106.514 | 1.134x |
| TensorRT RADIO FP32 | 81.674 | 1.481x |
| Both | 67.055 | 1.804x |

The [designated repeat](results/radio-moe-ab-20261202-205253-839950925/summary.json) has six of 16 ordinary passes and one component pass with host-clock disagreement. The [idle diagnostic](results/clock-check-20261202T130909-963593Z.json) also shows disagreement and backward UTC jumps. The [December 3 rerun](results/radio-moe-ab-20261203-155406-856254026/summary.json) gives 118.979 -> 65.071 ms, 1.827x, with all 20 internal clock checks passing after the clock intervention. Its Windows clock probes ended before the GPU run; concurrent external coverage remains absent. Keep this new evidence distinct from the historical designated reference. The [later December 2 detailed profile](results/radio-moe-ab-20261202-214552-335048992/summary.json) is retained for bottleneck diagnosis, not selected for its higher speedup.

Strict MoE agreement checks use rtol=1e-4, atol=1e-5. The one-to-one RADIO shape criterion was revised after diagnosing point ordering; FP16 still fails seed 2 at 1.008126 mm against the retained 1 mm RMS limit. Only RADIO FP32 passed the example checks used here. On a labeled two-scene ROPE subset (37 frames / 186 objects), original, batched MoE, and RADIO FP32 + batched MoE all achieve class-mean 3D IoU AUC50 **28.6857%**, with zero exclusions and passing per-object pose/size checks. Combined accuracy delta is **0.0000 percentage points**. Shape reconstruction is disabled in this evaluator. Validated GPU energy remains pending. T4 AUC50 values are separate experiments and must not be attributed to this laptop.

Original versus MoE-only component time in the designated repeat is 17.766 to 4.033 ms, measured in separate instrumented passes. Packed expert weights cost 256.375 MiB. CUDA events include stream gaps; PyTorch memory peaks exclude TensorRT allocations.

Current delivery order: **A4 -> A0 -> A1 -> A2 -> A3**, with optional work afterward. See [execution plan](execution_plan.md) and [handoff for B](handoff_for_B.md). Raw repository files contain identifying paths and links and are not an anonymous submission artifact.

# Install

This is an experiment handoff using an **existing F2G Ubuntu environment and locally built RADIO engine**, not a complete fresh-PC installer. Model weights, datasets, third-party source, and generated engines are not included.

Required existing inputs:

- F2G source revision `6141733a61d9a6e764bb0a72d2c5ecde06adc1db`, installed in its `.venv`, with CUDA extensions and `examples/rope/`.
- RADIO source revision `fbd19ec1e68483482d7d96a59cb639880a8b33ed` at `third_party_local/RADIO`.
- `weights/f2g-pose.pt` and `weights/radio-v2.5-l_half.pth.tar`.
- TensorRT 10.9.0.34 SDK, CUDA 12.8 toolkit, ONNX 1.17.0, ONNX Runtime 1.20.1, SciPy, and the F2G dependencies. Exact installed packages and checkpoint hashes are recorded in each run's `metadata.json`.
- The reviewed teammate export at revision `0f0df79dba96d814539da94820a08fd34e6ea0c1`. Set `F2G_TEAMMATE_SOURCE` to its `source/` directory; the neighboring `commit.txt` must be retained. A newer export is not automatically accepted.

# Quick start

Inspect `results/` immediately; no GPU or model installation is needed to read the saved results.

From the repository directory in Ubuntu, diagnose clocks first:

```bash
python3 scripts/check_f2g_clocks.py
```

For the existing prepared laptop environment, after investigating clock disagreement:

```bash
export F2G_ROOT="$HOME/projects/f2g_pose"
export F2G_TRT_SDK="$HOME/sdk/TensorRT-10.9.0.34"
export F2G_TEAMMATE_SOURCE='/path/to/workspace/f2g-radio-update/0f0df79dba96-HeYYBAbg/source'
F2G_RADIO_MODE=fp32 bash scripts/run_f2g_radio_moe.sh
```

The teammate path above is the original laptop path; point it at the reviewed export on another machine. Do not copy an engine from another GPU. If the local engine is absent, the runner stops and explains isolated build recovery from a locally validated export. No automatic FP16 fallback occurs.

The runner checks numerical outputs before timing, records four variants, and copies results into `f2g-profile-results/`. Engine construction, weight packing, and switching variants are outside warmed prediction latency. Timing includes CPU preprocessing and pose+shape inference. The run is not a training task.

# Combined accuracy

The prepared laptop can evaluate RADIO FP32 + batched MoE on the same 37-frame / 186-object subset without waiting for energy:

```bash
bash scripts/run_f2g_accuracy_combined.sh
```

The wrapper pins the successful December 3 original-accuracy and FP32-engine references in the existing F2G checkout. Override `F2G_ACCURACY_BASELINE` / `F2G_RADIO_REFERENCE` only to point at matching successful references. It reuses the verified batch-1 engine and reports original/combined AUC50 and its percentage-point change. Both adapters must run on every object. The [completed GPU run](results/accuracy-both-20261203-212926-145820678/accuracy_comparison.json) matches original AUC50 at **28.6857%** (delta 0 pp); strict pose/size diagnostics and every-object adapter audits pass. This is pose/size evaluation, not a timing or energy result.

Current order: concurrent clock evidence and combined accuracy are obtained; next per-frame batching and cumulative performance ablation. Energy remains pending and does not block these tasks.

# Batching preflight

On the prepared laptop, after combined accuracy:

```bash
bash scripts/run_f2g_batch_preflight.sh
```

Checks original/MoE pose predictions at same-frame capacities 1/2/4/8/16, with PyTorch RADIO FP32. This validates batching before a new TensorRT engine build; the existing engine remains batch 1. The completed GPU preflight passes all ten original/MoE checks on 186 objects, with no OOM (MoE peak Torch allocation 2.13 GiB). The fixed subset has only 4 or 6 objects/frame, so capacities 8/16 never produce actual batches of those sizes. Saves raw predictions, occupancy, strict checks and Torch memory peaks. This is not a timing/energy study. Next, on that same prepared laptop:

```bash
bash scripts/run_f2g_radio_batch.sh
```

Builds a separate RADIO FP32 engine with minimum/optimal/maximum batches 1/4/6 in a process without loaded F2G, then checks RADIO features and all 186 pose/size predictions with/without MoE. Reuses the checked ONNX; preserves the old batch-1 engine. The engine builds and representative features pass, but GPU pose/size validation is **REVIEW for two objects**. Do not use this candidate for final timing yet; see [batch validation review](batch_validation_review.md). This step makes no timing, AUC or energy claim. Next diagnose the two affected objects, reusing both engine caches:

```bash
bash scripts/run_f2g_batch_diagnostic.sh
```

The GPU trace completed: the main mismatch is amplified by a near-tied expert selection flip; the other object has small numerical drift. Repeat/hook checks pass. Candidate REVIEW remains and its AUC impact is unmeasured. It compares PyTorch, the accepted batch-1 engine and the new batch engine, capturing stages and expert routing while retaining strict thresholds. See the execution plan for remaining GPU preparation and cumulative ablation work.

# Batching latency and throughput

Same-frame batching (data parallelism) on the same 37 frames / 186 objects, pose/size only, FP32/TF32 off. Reuses the validated engines; no build:

```bash
bash scripts/run_f2g_batch_perf.sh                 # full run, about 45 minutes on AC power
bash scripts/run_f2g_batch_perf.sh --rounds 1 --sweeps 1   # quick check, not reportable
```

For final timing on WSL, launch it through `check_f2g_clock_host.py --run-script` from Windows so the host clock probe covers the whole run. Each configuration must first reproduce its saved validated predictions; the run stops otherwise. Run on AC power: battery mode changes the results.

[Completed run](results/batch-perf-20261204-121857-624029779/summary.txt), 4 rounds, all clock checks and correctness gates pass:

| Configuration | Objects/s | vs original | Frame latency (ms) | Average object done (ms) |
|---|---:|---:|---:|---:|
| Original | 8.82 | 1.00x | 569 | 381 |
| RADIO FP32 + MoE, accepted batch-1 engine | 16.69 | 1.89x | 301 | 214 |
| RADIO FP32 + MoE, whole-frame batching | 18.78 | 2.13x | 268 | 279 |

Whole-frame batching adds 1.12x throughput over the accepted configuration and lowers frame latency, but individual objects wait longer. With PyTorch RADIO it gives no gain. CPU preparation (~65 ms per frame) is not batched and is now the next limit. The batching engine keeps a strict numerical REVIEW on 2 of 186 objects (no AUC50 decrease). Details: [optimization record, I05](optimization_record.md).

# CPU prefetch pipeline

Pipeline parallelism: a CPU worker prepares the next frame while the GPU runs the current one. GPU work is unchanged, so predictions are identical to the validated ones.

```bash
bash scripts/run_f2g_prefetch_perf.sh                  # about 20 minutes on AC power
```

[Completed run](results/prefetch-perf-20261204-140719-734339786/summary.txt), 4 rounds, all gates and clock checks pass:

| Configuration | Objects/s | x sequential | Frame latency (ms) | Queue wait (ms) |
|---|---:|---:|---:|---:|
| RADIO FP32 + MoE, batch 1, sequential | 16.49 | 1.00x | 305 | 0 |
| same, with prefetch | 20.31 | 1.23x | 730 | 411 |
| RADIO FP32 + MoE, whole-frame batching, sequential | 18.61 | 1.00x | 271 | 0 |
| same, with prefetch | 23.76 | 1.28x | 621 | 325 |

**Throughput** is objects completed per second over the measured stream. **Frame latency** runs from a frame's preparation start to its decoded poses. Prefetch raises throughput to the GPU-bound limit, but frames wait in the queue because the CPU prepares faster than the GPU consumes. Threads and processes perform the same. Details: [optimization record, I06](optimization_record.md).

# Final cumulative ablation (A3)

One session, all optimizations added one at a time, 7 rounds with every condition in every position once:

```bash
bash scripts/run_f2g_ablation.sh                       # about 37 minutes on AC power
```

[Completed run](results/a3-ablation-20261204-143935-827615537/summary.txt): all correctness gates and clock checks pass.

| Condition | Objects/s | x C0 | x previous step | Frame ms (mean / p95) | Avg object done (ms) | Queue (ms) |
|---|---:|---:|---:|---:|---:|---:|
| C0 Original, batch 1 | 8.73 | 1.000 | — | 575 / 710 | 371 | 0 |
| C1 + TensorRT RADIO FP32 | 13.60 | 1.545 | 1.545 (vs C0) | 372 / 470 | 250 | 0 |
| C2 + batched MoE | 16.54 | 1.892 | 1.208 (vs C1) | 307 / 383 | 211 | 0 |
| C3 + whole-frame batching | 18.71 | 2.125 | 1.129 (vs C2) | 271 / 334 | 271 | 0 |
| C4 + CPU prefetch, depth 2 | 23.65 | 2.715 | 1.273 (vs C3) | 623 / 783 | 623 | 327 |
| C5 CPU prefetch, depth 1 | 23.78 | 2.710 | 1.275 (vs C3) | 418 / 517 | 418 | 126 |
| C6 Batched MoE only | 9.97 | 1.134 | 1.134 (vs C0) | 505 / 618 | 330 | 0 |

From original to all optimizations: **2.71x throughput** with no AUC50 change on the 186-object subset. Prefetch depth 1 (C5) is the recommended final configuration. The only AUC50 difference seen with batching (+0.016 pp at capacity 4) is metric sensitivity on one symmetric object, not an accuracy gain ([batch validation review](batch_validation_review.md)). Details and the memory caveat: [optimization record, I07](optimization_record.md).

# Latency at camera rate (O2)

Frames arrive at fixed rates, like a camera; latency is measured from arrival to decoded poses:

```bash
bash scripts/run_f2g_camera_rate.sh                    # about 23 minutes on AC power
```

[Completed run](results/camera-rate-20261204-154534-862058947/summary_corrected.txt), median latency in ms:

| Configuration | 1 fps | 2 fps | 3 fps | 3.5 fps | 4 fps | 4.5 fps | Highest sustained |
|---|---|---|---|---|---|---|---|
| C2 accepted batch 1 | 353 | 353 | 413 (p95 796) | backlog | backlog | backlog | 3 fps |
| C3 whole-frame batching | 314 | 314 | 314 | backlog (3.38 achieved) | backlog | backlog | 3 fps |
| C5 batching + prefetch depth 1 | 319 | 317 | 319 | 321 | 327 (p95 411) | backlog (4.31 achieved) | **4 fps** |

Below capacity, prefetch adds almost no latency; it raises the highest sustained rate from 3 to 4 frames/s. Details: [optimization record, I08](optimization_record.md).

# Implementation

The original-versus-MoE energy runner has completed its first GPU test. Subsequent native Windows NVML and NVIDIA CLI checks reproduce invalid telemetry; see the [energy telemetry review](energy_telemetry_review.md) before running another energy experiment. Energy remains REVIEW: counter readings imply 4.9-12.0 kW, so the observed 8.250 -> 7.900 J/object power-integral estimates are diagnostic only. Concurrent Windows clocks pass throughout this 661-second workload. A separate initial latency-control pass contains a 51.9-second pause; its REVIEW flag is retained. See the optimization record for details. To run the same protocol:

```bash
bash scripts/run_f2g_moe_energy.sh
```

It uses the existing F2G environment, installs `nvidia-ml-py` only if missing, reuses numerical checks and records four power-trace pairs of 400 repeated-object predictions. No TensorRT engine is needed. Results copy into `f2g-profile-results/moe-energy-*/`. This is a single-object telemetry experiment, not labeled-subset energy or A3. Counter/power disagreement over 20% leaves REVIEW and accepted energy ratios unset. The readings estimate GPU energy, not whole-system energy or independently calibrated power.

For WSL, the Windows `check_f2g_clock_host.py --run-script` option accepts the absolute Ubuntu path to this shell runner. It launches that workload after the first clock sample and probes until its exit, avoiding the earlier missed-overlap problem. The Ubuntu command alone has internal clock checks only. See the local `f2g_command.md` step 25 for the prepared laptop's exact Windows command. The completed GPU run and concurrent clock report are archived in `results/`; a completed run does not mean accepted energy measurements.

- `f2g_moe_batched.py`: batches expert matrix multiplications, retaining routing and FP32 math. All expert tokens are still computed; this targets launch/synchronization overhead, not sparse computation.
- `f2g_radio_trt.py`: reversible TensorRT RADIO substitution using intermediate layers 8, 16, and 23. Uses the teammate's eager-attention exporter.
- `benchmark_f2g_radio_moe.py`: numerical gates, balanced variant order, separate component profiling, and timing review flags.
- `build_f2g_radio_engine.py`: isolated engine construction without a loaded F2G model.
- `profile_f2g_original.py`: original inference and component instrumentation.
- `check_f2g_clocks.py`: read-only idle clock diagnostic, requiring only Python's standard library.
- `run_f2g_moe_energy.py` / `f2g_energy.py`: separate original/MoE energy experiment, raw power traces, matched integration windows and conservative sensor checks.
- `check_f2g_clock_host.py`: Windows-reference elapsed-time probe; optional coordinated Ubuntu workload launch.
- `benchmark_f2g_frame_batching.py` / `f2g_batch_perf.py`: same-frame batching latency/throughput with reproduction gates, rotated rounds and per-frame/per-object timing.
- `benchmark_f2g_prefetch.py` / `f2g_pipeline_perf.py`: CPU prefetch pipeline (thread/process workers, bounded queue) with the same gates and timing.
- `benchmark_f2g_ablation.py` / `f2g_ablation.py`: A3 single-session cumulative ablation (Latin-square rounds).
- `benchmark_f2g_camera_rate.py` / `f2g_camera_rate.py`: fixed-arrival-rate latency with a paced feeder and bounded prefetch.
- `diagnose_f2g_iou_jump.py`: CPU check of the capacity-4 IoU jump of flashlight object 80 with the official metric.

Source: [F2G-Pose](https://github.com/jrryzh/F2G-Pose), [RADIO](https://github.com/NVlabs/RADIO), and the [teammate workflow](https://github.com/samirkema/energy-aware-edge-perception). The integration does not modify checkpoints or upstream working trees. Script bytes are preserved because adapter hashes participate in cache identity.

CPU checks (NumPy/SciPy required for integration checks):

```bash
python scripts/test_f2g_radio_moe.py
python scripts/test_build_f2g_radio_engine.py
python scripts/test_profile_f2g_original.py
```

Run `python scripts/test_f2g_moe_batched.py` in the PyTorch environment for the MoE checks. CPU tests do not establish GPU performance. Same-frame batching and the new TensorRT engine have been tested. All ten configurations show no AUC50 decrease on 186 objects, but numerical routing differences and one IoU discontinuity remain under review. See [batch validation review](batch_validation_review.md); cumulative timing and energy remain unfinished.
