# F2G-Pose optimization record

Living experiment log; updated December 3, 2026. Scope: our F2G-Pose experiments on the RTX 5060 laptop; YOLO experiments are separate.

**Designated provisional reference: I03b, December 2, 20:52, 1.804x (120.751 to 67.055 ms/object).** Retain this reference until A0 is resolved; later 1.85x runs are diagnostic history, not selected replacements. Numerical checks pass, but timing is provisional and no held-out dataset accuracy has been measured.

## How we keep iterating

Append an entry after each optimization attempt or benchmark rerun. Keep earlier numbers and failed attempts. A rerun gets a new run ID even when the implementation is unchanged; a code change gets a new revision. Update the current status below, and attach the result files before reporting a speedup.

| Iteration | Change / experiment | Current outcome |
|---|---|---|
| I01 | Dense batched MoE FP32 | 1.083x paired speedup; numerical and contemporaneous clock checks pass |
| I02 | Integrate TensorRT RADIO FP16 | Prediction check fails; no accepted timing |
| I03a | TensorRT RADIO FP32 + four-way comparison | Combined 1.851x recorded; numerical checks pass; timing REVIEW |
| I03b | Repeat the same FP32 implementation | Combined 1.804x recorded; numerical checks pass; timing REVIEW |
| I04 | Diagnose clocks and repeat on a stable host | Pending; idle diagnostic confirms clock disagreement |
| I04a | Detailed profile of the same combined implementation | 1.853x recorded; KDTree query identified; timing REVIEW, CUDA trace unavailable |

**Current implementation:** TensorRT RADIO FP32 + dense batched MoE. **Latest diagnostic run:** I04a. **Paper reference:** I03b. **Accepted final runtime result:** pending clock investigation. Do not select I03a merely because its recorded speedup is larger.

**Next:** follow [A4 -> A0 -> A1 -> A2 -> A3](execution_plan.md): selected RTX 5060 platform, reliable timing or scoped justification, MoE energy/AUC50, frame batching scalability, then cumulative ablation. The standalone KDTree worker candidate is deferred; GPU outlier filtering already exists in the teammate source and needs validation/integration. [Prepared handoff to B](handoff_for_B.md).

### Template for the next entry

Copy this block for each iteration; fill measured fields from saved artifacts. Use `pending` or `unavailable` when a run has not completed.

```text
Iteration / date:
Optimization name / hypothesis:
Code revision / run directory:
Change from previous implementation:
GPU / environment / input / precision / measurement protocol:
Baseline -> candidate mean ms/object:
Median paired speedup vs original:
Incremental speedup vs previous version (if directly measured):
Target component time / speedup (separate diagnostic):
Memory cost / setup cost:
Numerical checks / dataset accuracy / clock status:
Decision: keep / reject / investigate (reason):
Next experiment:
```

Use the same-run baseline for speedups. If hardware, inputs, precision, or measurement protocol changes, record it and avoid attributing the difference solely to the optimization. Preserve raw files and limits for failed checks as well as successful runs.

## I04a: deeper combined profiling (completed December 2, 21:45)

[Saved run](results/radio-moe-ab-20261202-214552-335048992/summary.json): exit 0, all numerical checks pass, including the added before/after-profiler check. Recorded original/MoE/RADIO/both means are **121.893/106.946/81.118/65.890 ms/object**; combined paired speedup **1.853x**, still provisional. Five ordinary passes and two component passes have clock disagreement. This repeats the same implementation, not a new optimization.

New finding: CPU preprocessing averages **13.607 ms** in the component pass. Separate cProfile capture of 10 calls measures KDTree query at **6.828 ms/object**, **49.9%** of profiled `prepare` time. RADIO remains **32.729 ms** (68.4% of model stream time); MoE is **4.497 ms**. The trace contains **zero CUDA activity events** because CUPTI reports `CUPTI_ERROR_INVALID_DEVICE`; it cannot distinguish RADIO kernel cost from synchronization. `aten::copy_` CPU time can include waiting, so it does not establish a memory-bandwidth bottleneck.

**Historical candidate (deferred by the December 3 A plan):** test exact KDTree query with 1/2/4 CPU workers. Keep k=51, eps=0, outlier threshold and random sampling unchanged; compare preprocessed arrays and complete predictions before measuring. No implementation or speedup for this candidate exists yet. Host-clock investigation continues. See [updated bottleneck analysis](bottleneck_analysis.md).

## Every completed timing comparison

Times are mean warmed prediction latency in ms/object. Speedup is the **median of four paired baseline/optimized ratios**, so it need not equal the ratio of the two displayed means. Dates/times identify local run folders. Compare each optimization against the baseline from its own run; do not compare baselines across dates as if they were optimization gains.

| Run | Optimization | Original ms | Optimized ms | Paired speedup | Validation |
|---|---|---:|---:|---:|---|
| Dec 1, 12:01 | Dense batched MoE FP32 | 165.844 | 154.033 | 1.083x | Checks pass; contemporaneous clock checks pass |
| Dec 2, 20:27 | Dense batched MoE FP32 | 121.588 | 111.588 | 1.130x | Checks pass; timing REVIEW |
| Dec 2, 20:27 | TensorRT RADIO FP32 | 121.588 | 79.505 | 1.534x | Checks pass; timing REVIEW |
| Dec 2, 20:27 | TensorRT RADIO FP32 + batched MoE | 121.588 | 65.666 | 1.851x | Checks pass; timing REVIEW |
| Dec 2, 20:52 repeat | Dense batched MoE FP32 | 120.751 | 106.514 | 1.134x | Checks pass; timing REVIEW |
| Dec 2, 20:52 repeat | TensorRT RADIO FP32 | 120.751 | 81.674 | 1.481x | Checks pass; timing REVIEW |
| Dec 2, 20:52 repeat | TensorRT RADIO FP32 + batched MoE | 120.751 | 67.055 | 1.804x | Checks pass; timing REVIEW |
| Dec 2, 21:45 diagnostic run | Dense batched MoE FP32 | 121.893 | 106.946 | 1.139x | Checks pass; timing REVIEW |
| Dec 2, 21:45 diagnostic run | TensorRT RADIO FP32 | 121.893 | 81.118 | 1.508x | Checks pass; timing REVIEW |
| Dec 2, 21:45 diagnostic run | TensorRT RADIO FP32 + batched MoE | 121.893 | 65.890 | 1.853x | Checks pass; timing REVIEW |

Sources: [Dec 1 MoE](results/moe-ab-20261201-120157-652620/summary.json), [Dec 2 first four-way run](results/radio-moe-ab-20261202-202704-368176852/summary.json), [Dec 2 repeated four-way run](results/radio-moe-ab-20261202-205253-839950925/summary.json). The three December 2 FP32 runs repeat the same optimization implementations; the third adds separate detailed profiling. [Third run](results/radio-moe-ab-20261202-214552-335048992/summary.json).

## Optimization 1: dense batched MoE experts, FP32

**Change:** pack expert weights and batch the expert matrix multiplications to reduce many small launches and synchronization overhead. Preserve routing, activation, output combination and FP32 math. All tokens still run through all experts; this does not implement sparse expert dispatch or reduce expert FLOPs.

**First result:** full prediction 165.844 to 154.033 ms, **1.083x** paired speedup. MoE alone takes 23.612 to 5.973 ms in a separate CUDA-event pass, **3.953x** diagnostic speedup. All 20 saved numerical checks pass for three sampling seeds, at rtol=1e-4 and atol=1e-5. That run's clock checks pass, although this is not independent calibration and later host-clock problems limit confidence in absolute timings.

**Cost:** packed weights add 256.375 MiB; peak PyTorch allocation increases from 1641.142 to 1898.543 MiB. Weight packing is excluded from warmed timing. [Implementation](scripts/f2g_moe_batched.py) / [first component measurements](results/moe-ab-20261201-120157-652620/component_comparison.json).

## Optimization 2: TensorRT RADIO

**Change:** use the teammate's eager-attention ONNX export and compile RADIO intermediate layers 8, 16 and 23 with TensorRT. Preserve original CPU preprocessing and the remaining PyTorch model. Engine build and swapping implementations are excluded from warmed timing. [Adapter](scripts/f2g_radio_trt.py).

| Attempt | Outcome | Measured inference speedup |
|---|---|---|
| Dec 1, initial FP16 integration | Process killed during engine build | Unavailable |
| Dec 2, recovered FP16 integration | Engine runs; prediction validation fails before timing | Unavailable |
| Dec 2, FP16 shape diagnosis | After allowing point reordering, seed 2 still exceeds the 1 mm matched RMS limit: 1.008126 mm | Unavailable; not accepted |
| Dec 2, initial FP32 control | Process killed during engine build with F2G loaded | Unavailable |
| Dec 2, isolated build + FP32 comparison | Numerical checks pass; first four-way result | 1.534x, provisional |
| Dec 2, FP32 repeat | Numerical checks pass again | 1.481x, provisional |

The FP16 [saved review](results/radio-moe-ab-20261202-170855-823720066/shape_review_v2.json) reports matched RMS 0.067050 / 0.012527 / 1.008126 mm for seeds 0/1/2. Point reordering explained much of the old indexed error. The revised one-to-one matching criterion was introduced after diagnosis; it is not independent accuracy validation, and its 1 mm limit was retained.

FP32 is the successful control, not an FP16 speed result. In the December 2, 20:52 RADIO-only component pass, RADIO takes 72.344 to 31.919 ms (**2.267x** diagnostic speedup). PyTorch memory accounting excludes TensorRT allocations, so its lower reported peak does not establish total GPU memory savings.

## Optimization 3: combine TensorRT RADIO FP32 + batched MoE

**Change:** apply optimizations 1 and 2 together. No additional fusion kernel is implemented; the four-way comparison measures how they compose.

**First result:** 121.588 to 65.666 ms; **1.851x** paired speedup. **Repeat:** 120.751 to 67.055 ms; **1.804x** paired speedup. Both pass numerical checks, including strict MoE checks with each RADIO backend.

In the December 2, 20:52 run, adding MoE to RADIO gives **1.225x** paired speedup over RADIO alone; adding RADIO to MoE gives **1.596x** over MoE alone. These are separate measured comparisons, not multiplications of individual speedups. All remain provisional.

## Previous component times (December 2, 20:52)

Milliseconds from separate CUDA-event diagnostic passes; includes stream gaps. Transformer excludes MoE to avoid double counting. These model components exclude CPU preprocessing and do not sum to the ordinary prediction latency above. The original component pass also has host-clock disagreement.

| Component | Original | MoE only | RADIO only | Both |
|---|---:|---:|---:|---:|
| RADIO | 72.344 | 72.389 | 31.919 | 32.007 |
| Feature lifting | 1.315 | 1.321 | 1.402 | 1.417 |
| DGCNN | 2.790 | 2.783 | 3.076 | 3.029 |
| Transformer excluding MoE | 3.594 | 2.391 | 3.510 | 2.441 |
| MoE | 17.766 | 4.033 | 17.811 | 4.220 |
| Decoders | 0.913 | 0.808 | 0.869 | 0.852 |
| Other model work | 2.121 | 2.248 | 2.271 | 2.293 |

[Component source](results/radio-moe-ab-20261202-205253-839950925/component_comparison.json). Within the combined version, RADIO and MoE show diagnostic ratios of **2.260x** and **4.210x** against their original component times. These are not full-prediction speedups.

## Reliability changes and unfinished work

| Change | Purpose | Speedup claim |
|---|---|---|
| Isolated TensorRT build | Avoid building with the full F2G model in memory | No build-time or inference speedup measured |
| Correct profile-setter handling | Accept TensorRT's successful `None` return; validate stored shapes/profile index | Correctness fix, no speedup measured |
| Cache identity and export recovery | Reuse checked ONNX; keep different precision engines separate | Setup reuse, no quantified speedup |
| Raw predictions + one-to-one shape checks | Diagnose point-order changes while retaining strict MoE checks | Validation change, no speedup |
| Balanced variant order + clock diagnostic | Detect measurement problems | Measurement work, no speedup |
| Non-default CUDA stream | Proposed next performance investigation | Not implemented or measured |
| GPU preprocessing, feature lifting, DGCNN, other Transformer work, decoders | Outside our implemented optimizations | No separate optimization or speedup claim |

The [idle diagnostic](results/clock-check-20261202T130909-963593Z.json) records performance/UTC/raw elapsed times of **61.124/59.668/59.769 s**, with two backward UTC jumps. The first four-way run flags five ordinary passes; the repeat flags six ordinary passes and one component pass. Keep all observations and resolve clock consistency before final runtime claims. Held-out pose/shape evaluation is also pending.

Protocol: one ROPE object, batch 1, pose+shape output; PyTorch 2.7.1+cu128, TensorRT 10.9.0.34; FP32 and TF32 off in the successful runs. Three sampling seeds test numerical agreement, not three independent datasets. Checkpoints, versions and exact run settings are retained with the results. Teammate results on other GPUs are not included as our measured speedups.

## December 3: A0 clock diagnostic repeat

No optimization or new speedup. Saved `results/clock-check-20261203T052906-194269Z.json`: perf 61.230728 s, UTC 59.842201 s, raw monotonic 59.948364 s; two backward UTC jumps. Host timing remains unresolved; retain the December 2 20:52 provisional 1.80x reference. See `handoff_for_B.md` for the updated justification and GPU-event fallback limits.

## December 3: original subset accuracy baseline

`results/accuracy-original-20261203-134602-246375337`: exit 0; class-mean 3D IoU AUC50 **28.6856725%**, 186 objects / 37 frames / zero exclusions. Original PyTorch, FP32, TF32 off, batch 1, seed 0. Saved source hashes and finite prediction arrays verified locally. Dataset hashes were checked by the GPU runner. The official evaluator uses `return_shape=False`; this is pose/size accuracy, not full shape equivalence. No speedup or validated runtime claimed. MoE accuracy comparison is prepared; GPU execution and energy remain pending.

## December 3: original subset accuracy baseline

`results/accuracy-original-20261203-134602-246375337`: exit 0; class-mean 3D IoU AUC50 **28.6856725%**, 186 objects / 37 frames / zero exclusions. Original PyTorch, FP32, TF32 off, batch 1, seed 0. Saved source hashes and finite prediction arrays verified locally. Dataset hashes were checked by the GPU runner. The official evaluator uses `return_shape=False`; this is pose/size accuracy, not full shape equivalence. No speedup or validated runtime claimed. MoE accuracy comparison is prepared; GPU execution and energy remain pending.

## December 3: batched MoE subset accuracy confirmed

`results/accuracy-moe-20261203-135116-162019765`, exit 0, compared with `accuracy-original-20261203-134602-246375337`.

| Variant | Class-mean 3D IoU AUC50 (%) | Evaluated / excluded |
|---|---:|---:|
| Original FP32 | 28.68567251461989 | 186 / 0 |
| Batched MoE FP32 | 28.68567251461989 | 186 / 0 |

Difference: **0.0 percentage points** on this two-scene subset. Same weights, source, manifest, seed 0, batch 1, FP32 and TF32-off settings. RADIO remains original PyTorch. All eight MoE modules executed 186 times; packed copies total 256.375 MiB.

Recomputed raw per-object pose/size comparisons pass rtol=1e-4, atol=1e-5. Maximum absolute affine-entry difference 4.231929779e-6 (mixed rotation/translation units); size difference 5.960464478e-8 m. Ground truth and evaluated object order match exactly. Saved runner/source hashes and reference conditions verified. No measured AUC50 loss on these 186 objects; do not extrapolate to the 872-object T4 set or full ROPE test set. Official accuracy evaluation disables shape reconstruction. No new latency, speedup or energy claim; combined RADIO+MoE dataset accuracy and energy remain pending.

## December 3: Windows reference clock check

`results/host-clock-before-20261203T063326-656650Z.json`: peer exit 0, 239 samples, maximum round-trip 4.0084 ms, overall REVIEW. Recomputed the analysis from the raw samples. Raw monotonic passed relative agreement with Windows QPC in all five roughly 10-second windows. Adjusted performance/UTC clocks failed all five: midpoint rate errors approximately -1.65% to +1.04%, despite almost matching over the full minute. No backward UTC interval occurred in this run; the earlier backward jumps remain historical evidence.

Both guest systemd-timesyncd (active/enabled) and Hyper-V implicit synchronization are present. Next controlled test: temporarily stop the guest service and repeat the same Windows comparison. This is a supported hypothesis, not an established fix. No configuration change has been performed by this editing session. Keep end-to-end timing provisional and energy pending; raw-clock agreement here does not validate previous timings or loaded benchmarks.

## December 3: stopping guest NTP did not resolve timing

`results/host-clock-after-20261203T063805-675748Z.json`: peer exit 0, overall REVIEW. The report confirms systemd-timesyncd inactive but still enabled at boot. Hyper-V implicit synchronization remains enabled. Windows elapsed bounds 60.229792-60.231630 s; raw monotonic 60.230722 s; adjusted performance counter 60.047544 s (about 0.304% slow overall). Raw time passes all five roughly 10-second windows; adjusted clock midpoint rate errors range from -1.866% to +0.884%. No backward UTC intervals occurred. The report's 23 UTC-vs-raw differences over 10 ms are interval disagreements, not proof of 23 discrete clock jumps.

Raw analysis recomputed locally. A stop-only intervention did not establish a fix or prove the cause. Next proposed test: disable guest timesyncd across startup, perform a clean WSL shutdown/restart, and repeat the host-reference check. This has not yet been executed. Disable can be undone with `sudo systemctl enable --now systemd-timesyncd.service`. Keep timing provisional and energy pending. If the clean restart also fails, validate raw monotonic under GPU load before considering a separately versioned timing implementation, or use native Linux; do not keep repeating the identical idle test.

## December 3: clean restart passes idle clock comparison

`results/host-clock-repeat-20261203T064310-065929Z.json`: PASS_RELATIVE, peer exit 0, 239 samples. Guest systemd-timesyncd is confirmed inactive/disabled; Hyper-V implicit synchronization remains enabled. Windows elapsed bounds 60.100494-60.102362 s; performance counter 60.101467 s; raw monotonic 60.101479 s; UTC 60.101466 s. All three clocks pass the 0.1% criterion in all five roughly 10-second windows; worst window ratio bound is within 0.01212% of Windows. No backward UTC intervals or UTC/raw interval differences over 10 ms. Raw analysis independently recomputed.

The combined intervention (disable guest NTP and restart WSL) restored relative agreement in this idle observation. It does not isolate the causal contribution of either action or prove long-term stability. Next: four-way FP32 benchmark while the Windows reference probe runs concurrently, recording any coverage gaps and keeping all flags. Old 1.80x timing remains provisional until a fresh workload run is inspected; energy-sensor validity is separate.

## December 3: two five-minute clock checks pass; workload evidence missing

`host-clock-repeat-20261203T065429-516437Z.json` and `host-clock-repeat-20261203T070023-536570Z.json` both pass relative Windows agreement over approximately 300 seconds and all 29 short windows per run, with zero detected backward UTC intervals or UTC/raw interval disagreements over 10 ms. Both peer processes exit 0; raw analyses recomputed locally. The earlier `064932` report remains INCOMPLETE and is not counted as a pass.

No new four-way benchmark output has reached the shared results folder; the latest is still December 2. Therefore GPU workload overlap and new latency are unverified. Do not request another identical idle check; next obtain the Ubuntu benchmark output or its terminal error. These observations strengthen clock stability evidence but do not retroactively validate earlier performance or energy measurements.

## December 3: four-way rerun completes without internal clock flags

Run `radio-moe-ab-20261203-155406-856254026`: exit 0, COMPARISON_COMPLETE, no issues. All 16 ordinary plus four component clock checks pass. Independently verified all 16 ordinary CSV means, recomputed median paired speedups and all saved prediction gates, and checked script/prediction archive hashes.

| Variant | Mean ms/object | Median paired speedup vs original |
|---|---:|---:|
| Original | 118.979445 | 1.000x |
| Batched MoE | 104.853911 | 1.132x |
| TensorRT RADIO FP32 | 78.978681 | 1.506x |
| RADIO FP32 + batched MoE | 65.071005 | 1.827x |

MoE diagnostic CUDA time: original 17.4261 ms -> MoE-only 4.2778 ms. Combined model 47.9223 ms: RADIO 32.8901, lifting 1.4779, DGCNN 3.2274, Transformer excluding MoE 2.6006, MoE 4.5210, decoders 0.8509, other 2.3542. These are separate instrumented CUDA-event passes including stream gaps. Packed weights +256.375 MiB; Torch peaks exclude TensorRT allocations. Original first/last drift -2.479%.

Important validation boundary: the latest Windows clock recording ended at 07:05:23 UTC; this benchmark was created at 07:54:09 UTC. There is **no concurrent external clock coverage**. This is the first saved rerun with no internal timing flags after the clock intervention, not proof of independently validated timing under GPU load. Preserve December 2's designated 1.80x provisional paper reference until the A0 timing decision is finalized; retain this newer 1.827x run as explicit post-intervention evidence rather than silently replacing history. Four rounds of one repeated example are not A3 or independent process repetitions. No new energy or combined dataset accuracy result.

## December 3: prepare the MoE energy experiment (execution pending)

Added a separate runner that retains the existing MoE actual-input/three-seed correctness gates and latency control, then measures four alternating original/MoE pairs of 400 predictions with at least ten seconds of warmup per pass. RADIO remains PyTorch, FP32/TF32 off, batch one, full pose+shape. This repeats the bundled object to investigate telemetry; it is not labeled-subset energy and does not complete A1 or A3.

The sampler saves every raw NVML power/counter reading with query timestamps and latency, integrates on CLOCK_MONOTONIC_RAW over synchronized workload boundaries, and compares clocks and both energy estimates. REVIEW conditions retain diagnostic values but withhold accepted energy ratios; the former counter disagreement is not ignored. Whole-GPU energy includes background activity and has no idle subtraction. Internal agreement is not calibration.

The Windows probe can now launch the Ubuntu runner after its first sample and continue through process exit. Tests cover this coordination, workload failure, integration boundaries, missing/reset/spiking telemetry, clock faults, and flushed traces: 15 CPU tests pass; Python compilation and Bash syntax pass. GPU execution and actual concurrent timing/power validation remain pending. No new measured speedup or energy result is claimed, and no TensorRT adapter/cache identity changed.

## December 3, 16:36: concurrent clocks pass; GPU energy remains REVIEW

Run `moe-energy-20261203-162515-236488413` completed with exit 0 and MoE correctness PASS. Host report `host-clock-repeat-20261203T082508-767272Z.json` passes the entire 661.257-second interval and all 65 short windows. No backward UTC intervals or UTC/raw interval discrepancies over 10 ms. All eight measured energy intervals lie inside the host probe's raw-clock coverage. Independently recomputed the host analysis, energy integrals, gates and paired ratios from raw traces; script hashes match. See `local_review.json` in the run folder.

| Quantity (energy passes, four means per variant) | Original | Batched MoE |
|---|---:|---:|
| Workload ms/object | 119.621 | 103.781 |
| Average GPU power W | 68.970 | 76.125 |
| Diagnostic power-integral J/object | 8.250 | 7.900 |

The diagnostic median paired energy reduction is 4.330%, but **no accepted energy reduction** is reported. Counter energy exceeds power-integral energy by 71.0-177.0x and implies 4,905-12,030 W. These counter readings are not credible laptop GPU energy measurements. This does not independently validate the alternative power readings; preserve REVIEW and null accepted ratios. Clock agreement does not repair sensor accuracy. One repeated bundled object is not the labeled-subset energy study.

The preceding separate latency control has one 51,868.713 ms prediction in its first original pass: pass mean 640.245 ms, median 119.429 ms. Cause unknown. Its original overall mean and drift are contaminated by this pause, and the run's timing REVIEW remains. Do not silently remove the outlier or replace prior four-way results with this control's aggregate. Later energy windows are stable enough to summarize diagnostically, with the flags retained.

Next: cross-check energy telemetry independently before another full energy run; do not request more identical idle clock probes. Combined RADIO+MoE dataset accuracy, labeled-subset energy, batching/scalability and cumulative ablation remain pending. This is new under-load relative clock evidence for this session, not retrospective validation of the earlier four-way run.
