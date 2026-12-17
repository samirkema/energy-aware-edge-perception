# F2G-Pose optimization record

Living experiment log; updated December 4, 2026. Scope: our F2G-Pose experiments on the RTX 5060 laptop; YOLO experiments are separate.

**Final single-session result: I07 (A3), December 4, 2.71x objects/s from original to all optimizations, all checks pass.** Historical pose+shape reference: I03b, December 2, 20:52, 1.804x (120.751 to 67.055 ms/object). Retain this reference until A0 is resolved; later 1.85x runs are diagnostic history, not selected replacements. Historical timing remains provisional. December 3 subset accuracy is now measured: original, MoE and combined all achieve 28.6857% on 186 objects; see the latest entry below.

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
| I05 | Same-frame batching (data parallelism), 186 objects, 4 rounds | Whole-frame batching 1.12x objects/s over accepted batch-1 combined; 2.13x over original; per-object wait +30%; all clocks pass; new engine numerical REVIEW |
| I06 | CPU prefetch pipeline (pipeline parallelism): prepare frame n+1 while the GPU runs frame n | 1.23x objects/s at batch 1, 1.28x with whole-frame batching; frame latency rises from queueing; threads = processes; all clocks pass |
| I07a | Flashlight object 80 IoU check (CPU) | Capacity-4 AUC50 +0.016 pp is metric sensitivity: reversed symmetry axis amplifies 3.4e-5 deg to 3.6 deg after calibration; control object stable |
| I08 | O2 camera-rate latency: frames arrive at fixed rates | Prefetch raises the sustained real-time rate 3 -> 4 fps at ~320 ms latency; its queueing cost only appears above capacity |
| I09 | O1: reduced-precision RADIO engines (TF32 / FP16 / mixed), AUC50 rule fixed in advance (drop <= 0.2 pp) | All ACCEPT: 28.69 / 28.69 / 28.72% vs 28.69% FP32 |
| I10 | O1: throughput of the final configuration with each precision | Mixed 64.2 objects/s (12.8 frames/s): 7.34x original, 2.70x over FP32 final; FP16 equal; TF32 1.29x |
| I11-I12 | O1: camera rate 3.5-13 fps | Mixed/FP16 sustain **11 fps** (10 Hz at 164 ms median); FP32 final 4 fps; TF32 5.5 fps; limit now CPU preparation |
| I13 | Component profile per RADIO precision (batched final configuration) | RADIO 162.5 -> 32.4 ms/frame with mixed (5.0x); rest of network unchanged (~39 ms); MoE now largest non-RADIO part (16.5 ms) |
| I14 | Parallel object preparation within a frame (4 threads / 4 processes) | Camera-rate latency -24% (165 -> 125 ms median at 11 fps); sustained rate unchanged (11 fps, GPU-bound); offline throughput 0.95x / 0.97x |
| I07 | A3 cumulative ablation, one session, 7 conditions x 7 Latin-square rounds | Original -> all optimizations 2.71x objects/s (8.73 -> 23.7); prefetch depth 1 keeps throughput with 418 ms frame latency; all gates and clocks pass |

**Current implementation:** TensorRT RADIO FP32 + dense batched MoE. **Latest updates:** December 3 combined subset accuracy and original/MoE batching verified; December 4 TensorRT batch build succeeds but numerical validation is REVIEW on two objects; no AUC50 decrease; I05 batching latency/throughput measured with full concurrent clock coverage (see the I05 entry at the end). I04a remains the detailed component profile. **Paper reference:** I03b. **Accepted final runtime result:** pending clock investigation. Do not select I03a merely because its recorded speedup is larger.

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

## December 3: energy failure reproduced with native Windows tools

Completed native Windows NVML and NVIDIA CLI cross-checks on the same RTX 5060 laptop / driver 591.91. Direct C-ABI NVML reports counter-implied 100.8 kW, power spikes and nonpositive readings. NVIDIA's own `nvidia-smi` records five readings above 500 W in 35 samples, peak 2,090,335.25 W. A later fresh-NVML-handle probe still reports counter-implied 48.0 kW and REVIEW. Handle refresh did not validate energy.

These probes launch no model workload and have uncontrolled background activity. They show that invalid telemetry is reproducible outside WSL and our Python binding, not the precise driver/firmware/power-state cause. Relative clock agreement remains a separate successful result. No accepted energy-saving claim; no clipping or guessed scale correction. See [energy telemetry review](energy_telemetry_review.md) for raw artifact paths, reference links and the short RTX 4060 PC preflight. Four host-tool and seven energy-analysis CPU tests pass; native probes were actually executed.

Next laptop work can proceed with combined RADIO+MoE dataset accuracy. Energy requires telemetry recovery or another validated platform; cross-GPU latency and energy must not be combined into a single operating point. The PC preflight uses only Windows Python and NVIDIA tools, so it can precede F2G setup.

## December 3: proceed without energy; combined accuracy prepared

User requested concurrent clocks -> combined accuracy -> batching/final ablation while energy stays unresolved. Concurrent relative clocks already pass under the MoE workload. Added `f2g_accuracy_radio.py` and a combined-accuracy launcher using the existing successful FP32 engine and the same 186-object original reference. It checks engine/source/runtime/weight identity and saved three-seed numerical gates, patches RADIO and MoE reversibly, verifies calls for every object and reports actual AUC50 change. Original/MoE strict requirements remain; combined strict comparisons are diagnostic rather than a fabricated accuracy threshold.

Seven CPU evaluator tests pass, including both adapters active together, restoration on exception, rejected FP16/unvalidated references, and retaining measured accuracy loss when strict equivalence fails. The actual saved FP32 reference passes the new gate. Python/Bash syntax checks pass. TensorRT adapter bytes/cache identity are unchanged. GPU execution remains pending; no new speedup or accuracy value is claimed.

Next implement same-frame batching capacities 1/2/4/8/16 and the cumulative performance ablation after inspecting combined accuracy. Report actual batch occupancy, correctness, latency, throughput and memory; energy stays unavailable. Larger-batch engines/runtime, GPU preparation and the six-condition schedule are not yet implemented.

## December 3, 21:29: combined accuracy completed; batching preflight prepared

Optimization: TensorRT RADIO FP32 + dense batched MoE (unchanged implementation). Run `accuracy-both-20261203-212926-145820678`, exit 0. Same two ROPE scenes, 37 frames / 186 objects, batch 1, seed 0, FP32/TF32 off, zero exclusions.

| Variant | Class-mean 3D IoU AUC50 | Delta vs original |
|---|---:|---:|
| Original | 28.6856725% | 0 pp |
| Batched MoE | 28.6856725% | 0 pp |
| RADIO FP32 + batched MoE | 28.6856725% | 0 pp |

Combined strict pose/size diagnostics pass rtol=1e-4, atol=1e-5: affine maximum absolute difference 9.074807e-6 (mixed rotation/translation units); size 1.490116e-7 m. RADIO and all eight MoE blocks execute 186 times each. Recomputed the saved comparison and verified identities/order, ground truth, finite arrays, provenance, source copies and adapter audits. Archived raw predictions and `local_review.json`. This is pose/size only, not completed shape or full ROPE accuracy. No new speedup or energy result.

Next: new `run_f2g_batch_preflight.sh` checks original/MoE same-frame batching with PyTorch RADIO, before a batch-capable TensorRT engine is built. Five CPU tests plus Python/Bash syntax checks pass; GPU preflight pending. The manifest contains 18 four-object frames and 19 six-object frames: capacities 8/16 both top out at actual batch 6. Do not claim actual batch-8/16 scaling from this subset. TensorRT batching, GPU outlier filtering and final cumulative performance ablation remain pending; energy stays unavailable.

## December 3, 21:43 result / December 4 integration: same-frame batching

Run `batch-preflight-20261203-214306-785801319`, exit 0, all ten original/MoE checks **PASS**, no OOM. Each pass evaluates the same 186 fixed observations. Actual batches: 1/2/4/6; capacities 8/16 both use only 4- and 6-object batches. Original batch 1 exactly reproduces the original accuracy reference. Every strict pose/size comparison passes rtol=1e-4, atol=1e-5; all eight module call audits match the plans. Recomputed 20 saved comparison reports locally; verified source copies, raw arrays, manifest indices and reference provenance.

| Preflight Torch allocation (MiB) | Batch 1 | Largest actual batch (6) |
|---|---:|---:|
| Original, PyTorch RADIO | 1641.3 | 1921.6 |
| MoE, PyTorch RADIO | 1899.8 | 2179.6 |

Packed MoE weights remain 256.375 MiB. These memory observations include Torch allocations only and are not a full GPU-memory comparison. No new AUC, latency, speedup or energy result.

Prepared `f2g_radio_batch.py`, isolated builder, validation runner and `run_f2g_radio_batch.sh`. Uses checked eager-attention ONNX, FP32/TF32 off, separate cache and min/opt/max batches 1/4/6, workspace 2 GiB. Validates per-object features at actual batch sizes and all 186 predictions for RADIO-only/both at each capacity. Preserves existing numerical limits and saved raw failures; unchanged batch-1 adapter/cache. Seven new CPU tests pass (profiles, failed build, cache identity, runtime bindings and restoration); actual engine build and GPU validation pending. Next step is ?29, then GPU outlier filtering and cumulative performance measurements with concurrent clocks. Energy remains unavailable.

## December 4, 08:41: new TensorRT batch engine builds; numerical checks fail

Run `radio-batch-check-20261204-084108-296173264`, exit 1, REVIEW. RADIO FP32/TF32-off profile min/opt/max 1/4/6 builds in isolation. All 13 representative feature comparisons pass at actual batch sizes 1/2/4/6. All ten full-subset passes execute, with correct adapter counts, but 21 of 35 strict reports fail. Failed-object union: indices 12 (chess) and 137 (cake). Raw checks recomputed locally and archived; large feature arrays indexed separately and retained locally.

New-engine batch 1 versus original: maximum rotation 0.470076 degrees, translation 0.008036 mm, size 0.037111 mm, at index 12. RADIO-only larger batches match its new batch-1 output; the discrepancy is present before batching. Combined capacity 2 differs from RADIO-only at index 12 and returns toward PyTorch-MoE. This motivates a routing/stage trace; it does not prove routing is the cause. No AUC loss or speedup is measured. Existing strict limits and REVIEW retained.

Next `run_f2g_batch_diagnostic.sh`: two affected objects at capacities 1/2; PyTorch, accepted batch-1 TensorRT and candidate engine, each with/without MoE. Saves stage arrays, expert sets/margins, repeated/hooked-vs-unhooked checks and reproduction checks. Five CPU tests pass; GPU diagnosis pending. No engine changes. Final ablation remains pending. Detailed interpretation: [batch validation review](batch_validation_review.md).

## December 4, 08:55: targeted trace identifies near-tied expert routing

Run `batch-diagnostic-20261204-085509-494578213`, exit 0, DIAGNOSTICS_COMPLETE_NOT_ACCEPTANCE. All 20 cases pass repeat and hooked-vs-unhooked comparisons; all available saved-run reproduction checks pass. Recomputed 40 repeat/hook checks and 18 stage comparisons from raw arrays. Source copies match. Essential predictions and summaries archived; large stage tensors remain local with a hash index.

Chess object 12: in the fourth MoE block (index 3), token 3 changes selected experts from **2+4** (PyTorch and old accepted engine) to **2+7** (new engine). Original probability boundary gap is 2.5332e-7, new gap 2.9802e-8. The MoE input relative L2 difference is only 6.35e-7, but its output relative difference jumps to 0.06624. A later block also changes a route, and final rotation differs by about 0.47 degrees. With batched MoE at capacity 2 the scores tie exactly and select 2+4 again, reproducing the previously observed return toward the PyTorch prediction. This trace supports near-tied routing as the amplification mechanism; it does not identify which TensorRT kernel introduced the initial small perturbation.

Cake object 137: no selected expert-set changes, only approximately 0.001646 degrees rotation difference at batch 1. Treat this separately from the chess object's route switch.

REVIEW stays intact. There is no new AUC or timing result. The accepted old-engine batch-1 result remains distinct. Next assess actual dataset AUC from the saved predictions and consider numerically closer engine execution; do not silently alter routing or relax thresholds to force a pass.


## December 4 saved batching accuracy

Step 31 completed, exit 0: all ten configurations evaluate 186 objects with zero exclusions. Original per-object metrics reproduce exactly. AUC50 is unchanged at 28.6856725% for capacities 1/2/8/16; capacity 4 is 28.7014620% (+0.0157895 percentage points), for both RADIO and RADIO+MoE. No aggregate accuracy drop observed on this subset. The small increase comes from one flashlight object whose IoU changes disproportionately to its tiny prediction perturbation; investigate metric sensitivity and do not claim improved accuracy. Numerical REVIEW remains, and there is no new speedup or energy measurement. See `batch_validation_review.md` and run `batch-saved-accuracy-20261204-092654-753891507`. Next: inspect the IoU discontinuity before final performance conclusions.

## I05, December 4: same-frame batching latency and throughput

```text
Iteration / date: I05, December 4, 2026 (12:18 run)
Optimization name / hypothesis: same-frame object batching (data parallelism); fewer, larger model calls amortize launch overhead
Code revision / run directory: scripts/benchmark_f2g_frame_batching.py; results/batch-perf-20261204-121857-624029779
Change from previous implementation: one model call per same-frame chunk (capacity 1/2/4/8; 8 = whole frame of 4 or 6 objects)
GPU / environment / input / precision / measurement protocol: RTX 5060 Laptop, WSL2, AC power; 37 frames / 186 ROPE objects; FP32, TF32 off; pose/size only; 4 rounds with rotated variant order, 1 warmup + 2 measured sweeps per configuration; frame timed from RGB-D in RAM to decoded poses (CPU prep + upload + forward + decode)
Baseline -> candidate: both-b1 16.69 -> both whole-frame 18.78 objects/s; frame latency 301 -> 268 ms
Median paired speedup vs original: both-b1 1.892x; both whole-frame 2.126x (objects/s, same-round ratios)
Incremental speedup vs previous version: whole-frame vs accepted batch-1 combined 1.120-1.128x in all four rounds
Target component time / speedup: GPU section per frame 237 -> 204 ms; CPU prep unchanged (~65 ms/frame)
Memory cost / setup cost: Torch peak 678 -> 958 MiB (excludes TensorRT); separate dynamic batch engine 1/4/6
Numerical checks / dataset accuracy / clock status: all 13 reproduction gates pass; new batch engine keeps numerical REVIEW (objects 12/137) with no AUC50 decrease (step 31); 52/52 pass clocks OK; host probe PASS_RELATIVE over the whole run
Decision: keep as the data-parallel result, reported with its latency trade-off and the engine REVIEW caveat
Next experiment: overlap CPU preparation with GPU work (pipeline parallelism); GPU outlier filtering; A3 cumulative ablation
```

| Configuration | Objects/s | x original c1 | x own c1 | Frame ms (mean / p95) | Avg object done (ms) | Torch peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| original c1 | 8.82 | 1.000 | 1.000 | 569 / 700 | 381 | 1641 |
| original c8 | 8.58 | 0.971 | 0.971 | 587 / 716 | 611 | 1923 |
| moe c1 | 10.03 | 1.137 | 1.000 | 501 / 605 | 338 | 1900 |
| moe c8 | 8.88 | 1.006 | 0.885 | 566 / 687 | 589 | 2180 |
| both-b1 c1 (accepted) | 16.69 | 1.892 | 1.000 | 301 / 367 | 214 | 678 |
| both c1 | 16.04 | 1.818 | 1.000 | 313 / 380 | 221 | 678 |
| both c2 | 17.62 | 1.995 | 1.099 | 285 / 344 | 225 | 735 |
| both c4 | 18.44 | 2.091 | 1.148 | 272 / 335 | 247 | 846 |
| both c8 (whole frame) | 18.78 | 2.126 | 1.168 | 268 / 326 | 279 | 958 |

Findings:

- **Batching helps only after TensorRT RADIO.** With PyTorch RADIO (`original`, `moe`), batching gives no gain (0.97x / 0.88x vs own capacity 1). With TensorRT RADIO, whole-frame batching gives 1.17x over its own capacity 1 and 1.12x over the accepted batch-1 engine.
- **Trade-off:** frame latency improves 11% (301 -> 268 ms), but the average object waits 30% longer (214 -> 279 ms), because each object completes with its whole frame.
- **Engine cost:** the dynamic 1/4/6 engine is about 4% slower than the static batch-1 engine at capacity 1, and batching first has to recover that.
- **Next limit:** CPU preparation is a constant ~65 ms per frame, about 24% of a batched frame, and batching does not reduce it.
- **Consistency:** both-b1 vs original is 1.87-1.90x per round (pose/size only), in line with the earlier pose+shape ~1.8x.

Other runs, kept as history and **not** used for results: `batch-perf-20261204-103806-845933375` (rounds 1-2 on battery; see `NOTE_power.txt`; its AC rounds 3-4 agree with I05 within a few percent) and `batch-perf-20261204-121536-361408938` (interrupted after 3 minutes; see `NOTE_interrupted.txt`). `local_review.json` in the I05 folder records an independent recomputation from the raw CSV/JSON files and script hash checks.

## I06, December 4: CPU prefetch pipeline

```text
Iteration / date: I06, December 4, 2026 (14:07 run)
Optimization name / hypothesis: pipeline parallelism; prepare frame n+1 on a CPU worker while the GPU runs frame n, hiding ~65 ms/frame of CPU preparation
Code revision / run directory: scripts/benchmark_f2g_prefetch.py; results/prefetch-perf-20261204-140719-734339786
Change from previous implementation: bounded prefetch queue (2 frames); GPU work and its order unchanged
GPU / environment / input / precision / measurement protocol: RTX 5060 Laptop, WSL2, AC power, 16 CPUs; 37 frames / 186 objects; FP32, TF32 off; pose/size only; 4 rounds, model and pipeline order rotated; 1 warmup + 2 measured sweeps as one continuous stream
Baseline -> candidate: batch 1 16.49 -> 20.31 objects/s; whole-frame batching 18.61 -> 23.76 objects/s
Median paired speedup vs sequential: 1.229x (batch 1), 1.279x (whole frame); every round 1.21-1.31x
Target component time: CPU preparation hidden; throughput now set by GPU time per frame (~240 / ~205 ms)
Memory cost / setup cost: one worker thread; bounded queue of 2 prepared frames
Numerical checks / dataset accuracy / clock status: all 10 reproduction gates pass (predictions identical to saved validated arrays); 40/40 pass clocks OK; host probe PASS_RELATIVE
Decision: keep; report with its latency trade-off
Next experiment: A3 single-session cumulative ablation including prefetch depth 1
```

| Model / pipeline | Objects/s | x sequential | Frame ms (mean / p95) | Prep ms | Queue ms | GPU ms |
|---|---:|---:|---:|---:|---:|---:|
| Batch 1, sequential | 16.49 | 1.000 | 305 / 372 | 66 | 0 | 239 |
| Batch 1, thread-1 | 20.31 | 1.229 | 730 / 896 | 72 | 411 | 247 |
| Batch 1, process-1 | 20.17 | 1.219 | 734 / 905 | 69 | 416 | 249 |
| Whole frame, sequential | 18.61 | 1.000 | 271 / 331 | 65 | 0 | 206 |
| Whole frame, thread-1 | 23.76 | 1.279 | 621 / 779 | 85 | 325 | 210 |
| Whole frame, process-1 | 23.79 | 1.275 | 620 / 776 | 87 | 322 | 210 |

Findings:

- **Prefetch hides CPU preparation.** Throughput reaches the GPU-bound limit (one frame per ~GPU time); the measured gains are close to the predicted ceilings (1.27x / 1.31x).
- **Threads equal processes, one worker is enough.** No GIL bottleneck; a second worker adds nothing because the GPU is now the bottleneck (thread-2 / process-2 in `summary.txt`).
- **Trade-off:** frame latency (preparation start to decoded poses) rises 305 -> 730 ms and 271 -> 621 ms, almost entirely queue wait: with depth 2 and a CPU faster than the GPU, prepared frames wait for the GPU. A3 measures depth 1.
- **Batching and prefetch stack:** whole-frame batching + prefetch gives 23.8 objects/s. Its ratio to the original (8.8 objects/s, I05) mixes two runs; A3 measures it in one session.

`prefetch-perf-20261204-140409-901689960` failed on a script argument bug before loading the model (history only; see its note). `local_review.json` in the I06 folder records an independent recomputation from raw files.

## I07, December 4: A3 cumulative ablation (final table)

```text
Iteration / date: I07, December 4, 2026 (14:39 run, 36.6 minutes)
Optimization name / hypothesis: measure every optimization cumulatively in one session so speedups are directly comparable
Code revision / run directory: scripts/benchmark_f2g_ablation.py; results/a3-ablation-20261204-143935-827615537
Change from previous implementation: none; combines I01-I06 plus prefetch depth 1
GPU / environment / input / precision / measurement protocol: RTX 5060 Laptop, WSL2, AC power; 37 frames / 186 objects; FP32, TF32 off; pose/size only; 7 conditions x 7 rounds (cyclic Latin square: every condition in every position once); 1 warmup + 2 measured sweeps per pass
Baseline -> final: 8.73 -> 23.65 objects/s (C4) / 23.78 (C5)
Median paired speedup vs original: C4 2.715x (2.66-2.76 over rounds), C5 2.710x (2.70-2.75)
Numerical checks / dataset accuracy / clock status: all 7 conditions reproduce their saved validated predictions before timing; 49/49 pass clocks OK; host probe PASS_RELATIVE over the whole run. C3-C5 use the batch engine (strict REVIEW on 2 of 186 objects, no AUC50 decrease)
Decision: final table. Recommended configuration: C5 (prefetch depth 1) - same throughput as C4 with 205 ms less frame latency
```

| Condition | Objects/s | x C0 | x previous step | Frame ms (mean / p95) | Avg object done (ms) | Queue (ms) |
|---|---:|---:|---:|---:|---:|---:|
| C0 Original, batch 1 | 8.73 | 1.000 | — | 575 / 710 | 371 | 0 |
| C1 + TensorRT RADIO FP32 | 13.60 | 1.545 | 1.545 (vs C0) | 372 / 470 | 250 | 0 |
| C2 + batched MoE | 16.54 | 1.892 | 1.208 (vs C1) | 307 / 383 | 211 | 0 |
| C3 + whole-frame batching | 18.71 | 2.125 | 1.129 (vs C2) | 271 / 334 | 271 | 0 |
| C4 + CPU prefetch, depth 2 | 23.65 | 2.715 | 1.273 (vs C3) | 623 / 783 | 623 | 327 |
| C5 CPU prefetch, depth 1 | 23.78 | 2.710 | 1.275 (vs C3) | 418 / 517 | 418 | 126 |
| C6 Batched MoE only | 9.97 | 1.134 | 1.134 (vs C0) | 505 / 618 | 330 | 0 |

Speedups are medians of same-round ratios; latency columns pool all measured frames. Throughput = objects completed per second over the measured stream; frame latency = one frame's preparation start to its decoded poses.

Findings:

- **Cumulative:** TensorRT RADIO gives the largest step (1.55x), then batched MoE (1.21x), batching (1.13x) and prefetch (1.27x). Each step's gain matches its separate study (I03, I05, I06), now confirmed in one session.
- **Prefetch depth 1 is the better final configuration:** same throughput as depth 2 (23.78 vs 23.65 objects/s) but frame latency 418 instead of 623 ms, because only one prepared frame waits. It is still slower per frame than without prefetch (271 ms): the throughput/latency trade-off remains.
- **Batching and prefetch raise throughput, not single-object latency.** The lowest object latency is C2 (211 ms); the highest throughput is C4/C5.
- **MoE alone (C6) gives 1.13x;** after TensorRT RADIO it adds 1.21x, because RADIO no longer dominates the time.

**Memory column not used:** in this run, Torch peak memory for C1-C5 was read after leaving each condition's context, whose exit moves PyTorch RADIO back to the GPU, so it shows a constant 1,585 MiB. C0 (1,641 MiB) and C6 (1,898 MiB) are valid. For TensorRT conditions use I05: 678 MiB at batch 1, 958 MiB with whole-frame batching (Torch only, excludes TensorRT). The script now reads the peak inside the context; timing was unaffected. Recorded in the run's `local_review.json`.

## I08, December 4: latency at camera rate (O2)

```text
Iteration / date: I08, December 4, 2026 (15:45 run, 22.7 minutes)
Optimization name / hypothesis: under a camera-like arrival rate below capacity, prefetch should not add the queueing latency seen in saturated A3 runs
Code revision / run directory: scripts/benchmark_f2g_camera_rate.py; results/camera-rate-20261204-154534-862058947
Change from previous implementation: none; measurement under fixed arrival rates 1, 2, 3, 3.5, 4, 4.5 frames/s
GPU / environment / input / precision / measurement protocol: RTX 5060 Laptop, WSL2, AC power; 37 frames / 186 objects, 74 frames per rate; FP32, TF32 off; pose/size only; 2 rounds, condition order rotated, rate order alternated; latency = frame arrival to decoded poses; nothing dropped
Numerical checks / clock status: all 3 conditions reproduce their validated predictions; all pass clocks OK; host probe PASS_RELATIVE
Decision: C5 is the recommended real-time configuration (4 frames/s sustained at ~320 ms median latency)
```

Median frame latency in ms (arrival to decoded poses), pooled over both rounds:

| Configuration | 1 fps | 2 fps | 3 fps | 3.5 fps | 4 fps | 4.5 fps | Highest sustained |
|---|---|---|---|---|---|---|---|
| C2 accepted batch 1 | 353 | 353 | 413 (p95 796) | backlog | backlog | backlog | 3 fps |
| C3 whole-frame batching | 314 | 314 | 314 | backlog (3.38 achieved) | backlog | backlog | 3 fps |
| C5 batching + prefetch depth 1 | 319 | 317 | 319 | 321 | 327 (p95 411) | backlog (4.31 achieved) | **4 fps** |

"Sustained" = achieved rate at least 97% of offered and no backlog growth on the same frames between the first and second sweep.

Findings:

- **Below capacity, prefetch costs almost no latency:** C5 stays at ~320 ms (vs 314 ms for C3) up to 3.5 frames/s, with near-zero queue wait. The 418-623 ms frame latency in A3 is a saturation effect: in A3 all frames are available at once.
- **Prefetch raises the real-time limit from 3 to 4 frames/s (+33%)** at the same latency. At 4.5 frames/s even C5 falls behind (4.31 achieved).
- **Batching lowers latency at every rate** (353 -> 314 ms) and raises the limit slightly (C3 just misses 3.5 frames/s).
- **Above capacity, latency grows without bound** (up to 3-5 s within 74 frames), so a deployment must stay below these rates or drop frames.

Measurement correction: this run's `summary.txt` "keeps up" column compared the first and last quarter of the stream, which mixes 4- and 6-object frames, and reported "NO" everywhere (about +110 ms apparent growth with no backlog). The corrected verdict compares the same frames between the two sweeps and was recomputed from `frames.csv`: `summary_corrected.txt` and `keeps_up_corrected.json` in the run folder. Latency, achieved rates and the time split are unchanged. The script now uses the corrected method.

## I09-I12, December 4: reduced-precision RADIO (O1)

```text
Iteration / date: I09-I12, December 4, 2026 (21:26 accuracy, 21:40 throughput, 21:53 and 22:12 camera rate)
Optimization name / hypothesis: tensor-core precision for the RADIO backbone (TF32, FP16, mixed = FP16 with normalization/softmax/reductions/pow/div/sqrt pinned to FP32); RADIO dominated GPU time
Code revision / run directories: scripts/f2g_radio_precision.py and companions; results/radio-precision-20261204-212611-824568460, precision-ablation-20261204-214004-875736655, precision-camera-20261204-215331-219178830, precision-camera-high-20261204-221213-453363080
Acceptance rule (fixed before running): AUC50 drop <= 0.2 percentage points from the FP32 original on all 186 objects (the gap the F2G-Pose authors call "marginal"; their own evaluation uses BF16). The strict FP32 tolerance does not apply to reduced precision.
GPU / environment / protocol: RTX 5060 Laptop, WSL2, AC power; final configuration = whole-frame batching + batched MoE + prefetch depth 1; throughput: 5 Latin-square rounds with C0 and C5 in the same session; camera rate: 2 rounds per rate
Numerical checks / clock status: original per-object metrics reproduced exactly; every timed condition reproduced its saved predictions before timing; all pass clocks OK; host probe PASS_RELATIVE for all three timing runs
Decision: mixed precision is the recommended final configuration (same speed as FP16, FP32 normalization/softmax for numerical safety)
Next experiment: parallel CPU preparation within a frame (CPU preparation now limits the camera rate); component profile of the mixed engine
```

| RADIO precision | AUC50 | Decision | Objects/s | vs original | vs FP32 final | Frame latency (offline) | Highest sustained camera rate | Median latency at 10 fps |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| FP32 (C5) | 28.69% | reference | 23.79 | 2.72x | 1.00x | 418 ms | 4 fps | n/a |
| TF32 (C7) | 28.69% | ACCEPT | 30.74 | 3.51x | 1.29x | 323 ms | 5.5 fps | n/a |
| FP16 (C8) | 28.69% | ACCEPT | 64.67 | 7.38x | 2.72x | 153 ms | 11 fps | 163 ms |
| **Mixed (C9)** | **28.72%** | **ACCEPT** | **64.21** | **7.34x** | **2.70x** | **155 ms** | **11 fps** | **164 ms** |

Findings:

- **Reduced precision keeps accuracy.** FP16 leaves AUC50 exactly unchanged; TF32 and mixed move it by +0.005 and +0.037 points (metric sensitivity, not gains). Individual poses differ from the FP32 engine by 0.10-0.27 degrees on average, up to 2.0-2.7 degrees on single objects; this is why the earlier strict / 1 mm shape checks rejected FP16 although dataset accuracy is unchanged.
- **FP16 / mixed make the final configuration 2.7x faster** (GPU time per frame 211 -> 77 ms) and 7.3x faster than the original. Speedup vs FP32 final ranges 2.56-2.76x over rounds.
- **The pose stage now meets a 10 Hz camera budget on this laptop GPU:** 10 fps sustained at 164 ms median latency (p95 174 ms); the limit is 11 fps. At 12 fps the wait before preparation grows while GPU queue wait stays ~4 ms: CPU preparation (one worker, ~65 ms per frame) is now the bottleneck, not the GPU (~75 ms per frame).
- **Caveat:** the GPU-time drop is larger than RADIO alone would suggest from earlier profiles; a component profile of the mixed engine should confirm where it comes from before strong claims. Laptop GPU and detector (~3 ms) excluded, as before.

Correction to the submitted paper: it states that FP16 was rejected and that the pose stage is 2.5x short of 10 Hz. Under an AUC50 criterion, FP16 / mixed are accepted and reach 11 fps. For rebuttal and camera-ready.

## I13, December 4: component profile per RADIO precision

Run `precision-profile-20261204-224718-826973206` (diagnostic CUDA events; batched final configuration without prefetch; every engine reproduced its saved predictions first). The first attempt (`222734`) failed on a script bug before any results.

| Component, ms per frame | FP32 | TF32 | FP16 | Mixed |
|---|---:|---:|---:|---:|
| RADIO | 162.5 | 118.9 | 31.7 | 32.4 |
| Feature lifting | 4.3 | 4.1 | 4.3 | 4.3 |
| DGCNN | 8.1 | 7.4 | 8.0 | 8.1 |
| Transformer excl. MoE | 7.6 | 7.3 | 7.5 | 7.7 |
| MoE | 16.3 | 15.6 | 16.3 | 16.5 |
| Decoders + other | 2.6 | 2.5 | 2.4 | 2.5 |
| Model total | 201.5 | 155.8 | 70.2 | 71.4 |
| Upload | 2.8 | 2.5 | 2.8 | 2.5 |
| RADIO share | 81% | 76% | 45% | 45% |

Findings: the I10 speedup comes entirely from RADIO (5.0x with mixed precision, tensor cores); the rest of the network is unchanged. RADIO is no longer dominant (45%); the dense batched MoE (all 8 experts per token) is now the largest non-RADIO stage. FP32 RADIO is compute-bound: 32.2 ms per object batched vs 32.0 at batch 1, which explains why batching helped little before.

## I14, December 4: parallel object preparation within a frame

Runs `parallel-prep-ablation-20261204-225112-059641588` (4 Latin-square rounds) and `parallel-prep-camera-20261204-225851-931543149` (10-16 fps, 2 rounds); all gates (C10/C11 reproduce C9 exactly) and clocks pass; host probe PASS_RELATIVE for both.

| | C9 mixed, 1 worker | C10 + 4 threads | C11 + 4 processes |
|---|---:|---:|---:|
| Offline objects/s | 64.49 | 61.40 (0.95x) | 62.77 (0.97x) |
| Highest camera rate kept in every round | 11 fps | 11 fps | 11 fps (12 fps in round 1 only) |
| Median / p95 latency at 10 fps | 163 / 179 ms | 122 / 136 ms | 124 / 134 ms |
| Median / p95 latency at 11 fps | 165 / 196 ms | 125 / 146 ms | 125 / 145 ms |

Findings: parallel preparation cuts camera-rate latency by about a quarter, because each frame's preparation is on its own arrival-to-pose path. It does not raise the sustained rate: all configurations saturate at about 12.2-12.9 fps achieved, set by GPU time per frame (~76 ms plus overhead). This corrects the earlier reading (I11-I12) that CPU preparation limits the rate. Offline throughput drops 3-5% from CPU contention with the GPU-driving thread; processes contend less than threads.

Next candidates: GPU-side, since the GPU is the limit: sparse top-2 MoE (16.5 ms/frame, ~4x fewer expert FLOPs) and CUDA Graphs for the post-RADIO network (~39 ms/frame of small kernels).

## I15, December 9: BF16 baseline and precision x parallelization factorial

Reviewers asked for a stronger baseline: the upstream F2G-Pose evaluation runs in BF16 autocast. `accuracy-original-bf16-20261209-191211-109316971` (official evaluator, 186/0 excluded): original BF16 AUC50 **28.7137%** (FP32 28.6857%), so BF16 passes the same 0.2-point rule. New timing conditions: C12 = original with BF16 autocast (same scope as upstream `evaluate.py`), C13 = mixed RADIO engine only (original MoE, batch 1, no prefetch). They have no saved reference at that precision/capacity, so their pre-timing comparison is recorded as `DIAGNOSTIC_NOT_A_GATE` and their predictions are saved.

Run `rebuttal-ablation-20261209-192935-935102313` (5 Latin-square rounds x 2 sweeps, all gates and clocks pass, host probe PASS_RELATIVE): C0 8.87, C5 23.97, C9 63.99, C12 15.49, C13 21.30 objects/s.

Invalid runs, kept as a record: `rebuttal-ablation-...191232` (unit tests only, no timing), `...191354` (killed, exit 137), `...191411` (a 1-round smoke run that ran concurrently with 191354; its C0 is halved). Two later launches failed at `set -o pipefail` because a launcher had CRLF line endings (host-clock files `...T131516`, `...T131548`; no result folders).

## I16, December 9: GPU headroom probes

Run `gpu-headroom-20261209-205147-303594257` (diagnostic; the mixed final configuration without prefetch first reproduced its saved predictions).

| Probe | Result |
|---|---|
| Sparse top-2 MoE (`f2g_moe_sparse.py`) vs dense batched, on captured real inputs | 16.51 -> 12.32 ms/frame (-25%), max abs diff 2.5e-5; balanced floor 3.55 ms; expert load max/mean median 1.72 (max 3.43) |
| Whole model, dense vs sparse MoE | 71.90 -> 68.48 ms/frame (1.05x); sparse predictions pass the strict check vs `mixed-capacity-8.npz` |
| TensorRT on a non-default stream | 71.10 -> 72.88 ms (no gain) |
| RADIO of frame i+1 overlapped with the rest of frame i (two streams) | 54.56 -> 53.07 ms (1.03x); overlapped outputs DIFFER from serial (cause not found; not pursued) |

## I17, December 9: sparse MoE in the final configuration (C14)

Run `sparse-ablation-20261209-212013-299400434` (6 Latin-square rounds x 2 sweeps; C14 strictly gated against `mixed-capacity-8.npz`; host probe PASS_RELATIVE). One session for all conditions:

| Condition | objects/s | x C0 (FP32 original) | x C12 (BF16 original) |
|---|---:|---:|---:|
| C0 original FP32 | 8.79 | 1.00 | - |
| C12 original BF16 | 15.66 | 1.78 | 1.00 |
| C5 FP32 parallel final | 23.95 | 2.72 | 1.53 |
| C13 mixed RADIO only | 21.16 | 2.40 | 1.36 |
| C9 mixed final | 63.91 | 7.26 | 4.11 |
| C14 C9 + sparse top-2 MoE | 64.69 | 7.38 | 4.13 |

Same-round medians: C14/C9 1.026x (0.94-1.04), C9/C13 3.02x (parallel techniques on top of precision). GPU time per frame 77.2 -> 74.4 ms.

## I18, December 9-10: roofline

Run `roofline-20261209-215019-178993159`: measured ceilings (FP32 GEMM 11.5 TFLOP/s, cuBLAS FP16 GEMM with FP32 accumulation 36.1, DRAM copy 341 GB/s) and FLOPs per component via `torch.utils.flop_counter.FlopCounterMode` (RADIO 291.7 GFLOP/object, MoE dense 17.18 / sparse 4.30, DGCNN 1.96, transformer excl. MoE 3.62, model 320.5). Bytes are a lower bound (parameters + boundary activations), so intensity is an upper bound. Times come from the saved profiles. Figure: `roofline.pdf`, points: `roofline_points.csv` (`scripts/plot_f2g_roofline.py`, CPU only).

The FP16 roof was re-measured in `graphs-roof-20261210-151338-421771036` (part A): cuBLAS with FP16 accumulation sustains 55.1 TFLOP/s (square) and about 50 at RADIO's shapes; the figure uses 55.1. Which accumulation TensorRT uses was not inspected. nvidia-smi SM clock readings in that run are implausible (180-390 MHz at 55 TFLOP/s) and are not used.

| Stage | Achieved TFLOP/s | Share of the relevant roof |
|---|---:|---:|
| RADIO PyTorch FP32, batch 1 -> TensorRT FP32 | 4.0 -> 9.0 | 35% -> 78% of FP32; batching raises intensity 5x, not throughput |
| RADIO TensorRT mixed, frame | 45.2 | 82% of the FP16 roof |
| MoE original loop -> batched (batch 1 / frame) | 1.0 -> 4.0 / 5.2 | 9% -> 35% / 45% of FP32 |
| MoE sparse, frame (executed FLOPs) | 1.8 | 15% of FP32 |
| DGCNN / transformer excl. MoE, frame | 1.2 / 2.4 | 11% / 21% of FP32 |
| Whole model, original -> final | 2.7 -> 22.6 | |

## I19, December 10: CUDA Graphs after RADIO

The first capture (`graphs-roof-20261210-151338-421771036`, part B) failed: upstream `transformer.index_points` builds its batch index on the CPU and copies it to the GPU (`torch.arange(B).to(device)`) 24 times per frame, which capture forbids. `f2g_capture_safe.py` creates it on the device (bit-identical; upstream files unchanged). All 34 PointNet++ kernel launches already pass a stream.

Run `graphs-roof-20261210-153735-600867086` (gate with the fix: reproduces `mixed-capacity-8.npz`):

| Batch | Eager ms | Graph ms | Gain | Replay vs eager (same / other frame) |
|---|---:|---:|---:|---|
| post-RADIO, 4 objects | 28.07 | 26.66 | 1.053x | identical / identical |
| post-RADIO, 6 objects | 43.38 | 41.35 | 1.049x | identical / identical |
| whole model, 4 objects | 53.42 | 51.50 | 1.037x | identical / identical |
| whole model, 6 objects | 81.86 | 79.76 | 1.026x | identical / identical |

Finding: the post-RADIO stages are not launch-bound; their low roofline efficiency comes from small, low-occupancy kernels. Sparse MoE, two-stream overlap and CUDA Graphs each give 3-5%. Remaining levers are kernel fusion/rewrites (grouped-GEMM MoE, DGCNN) or reduced precision, not further execution-level scheduling.
