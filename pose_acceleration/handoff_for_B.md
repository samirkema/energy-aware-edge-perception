# F2G-Pose progress handoff to B

Prepared December 3, 2026. This note is ready to hand off; it has not been sent to B. Personal filesystem paths and repository links are intentionally omitted. Do not submit raw repository artifacts as an anonymous paper supplement.

## A4: selected platform

Use the **NVIDIA GeForce RTX 5060 Laptop GPU** as the primary platform for F2G-Pose and YOLO11n. Both workflows already execute there. Replace the primary T4 performance discussion with measurements explicitly identified as RTX 5060 laptop measurements. If T4 results remain, present them as a separate platform and experiment, not a baseline for laptop speedups.

| Table 1 field | Recorded configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| GPU memory | 8 GB class; NVIDIA-SMI reports 8,151 MiB |
| OS/runtime | Ubuntu under WSL2; Linux kernel 6.6.87.2-microsoft-standard-WSL2 |
| Python | 3.10.12 |
| PyTorch | 2.7.1+cu128 |
| PyTorch CUDA runtime | 12.8 |
| TensorRT | 10.9.0.34 |
| Successful RADIO precision | FP32, TF32 disabled |
| Remaining model | FP32, TF32 disabled |
| Input / batch | ROPE example, pose + shape output, one object per prediction |

CPU model, power policy, and final measurement environment must be recorded for the final experiment. If native Linux is required for reliable timing, retain the GPU choice but update the OS and rerun comparisons; do not describe WSL measurements as native Linux measurements.

## Fixed provisional reference: December 2, 20:52 repeat

| Variant | Mean prediction ms/object | Median paired speedup vs original |
|---|---:|---:|
| Original | 120.751 | 1.000x |
| Batched MoE only | 106.514 | 1.134x |
| TensorRT RADIO FP32 only | 81.674 | 1.481x |
| RADIO FP32 + batched MoE | 67.055 | 1.804x |

Use **120.75 to 67.06 ms/object, 1.80x** as the designated provisional reference until A0 is resolved. Do not replace it with either 1.85x run because the number is larger. Keep later profiles as diagnostic history. Paired speedup is a median across four round-wise ratios, not the ratio of rounded table means.

MoE component time is **17.766 to 4.033 ms** in the original versus MoE-only diagnostic passes. Packed weights cost **256.375 MiB**. These component timings are separate from ordinary latency passes and include stream gaps. The implementation batches dense expert computation; it does not perform sparse token dispatch. Numerical checks pass at rtol=1e-4, atol=1e-5 on one object with three sampling seeds. This is not test-set accuracy.

RADIO FP16 fails the revised shape check for seed 2: **1.008126 mm** matched RMS exceeds the unchanged **1 mm** limit. A high feature cosine alone does not establish full prediction equivalence. Do not claim that FP16 is accepted on this laptop. AUC50 29.57/29.54 from the T4 experiment must not be attached to these laptop configurations.

## A0: written timing justification and limits

The designated repeat has six flagged ordinary passes out of sixteen and one flagged component pass. An independent idle diagnostic reports **61.124 s performance-counter time, 59.668 s UTC, and 59.769 s raw monotonic time**, with two backward UTC jumps. The cause and accurate reference clock have not been established. Therefore the recorded end-to-end latency and speedups remain **provisional**, even though numerical checks pass.

The December 3 repeat confirms disagreement: **61.230728 s performance-counter time, 59.842201 s UTC, and 59.948364 s raw monotonic time**. UTC has two backward jumps (offset changes of -0.692129 and -0.696396 s relative to the performance counter). Performance-counter elapsed time exceeds raw monotonic elapsed time by 2.14%; neither clock has been independently calibrated. A0's written justification is prepared, but reliable end-to-end timing is still unresolved. Prefer rerunning on native Linux with the same GPU. The permitted fallback is to report explicitly scoped **GPU-stream CUDA-event timing**, retaining all host-clock warnings. This fallback does not validate end-to-end frame latency, CPU preprocessing latency, or host-timestamped power integration. It must not be used to clear the existing REVIEW flag by relabeling the metric.

Existing model CUDA-event measurements are useful diagnostic evidence, not the requested final repeated experiment. CUDA events include stream gaps and are not pure kernel execution time. CUPTI activity capture currently fails with INVALID_DEVICE; component CUDA events still function.

**Repair candidate, not yet tested:** Ubuntu documents conflicts between guest `systemd-timesyncd` and Hyper-V implicit time synchronization on Ubuntu 24.04 and earlier. Check the active guest service and test temporarily stopping it before changing kernels or moving platforms. Our earlier diagnostic reports NTP active, but does not identify the responsible service. Similar WSL reports support this hypothesis; they do not establish our cause. After any apparent repair, compare against a Windows elapsed-time reference and rerun the measured workload. Sources: [Ubuntu time synchronization guidance](https://ubuntu.com/wsl/docs/stable/explanation/time-sync/), [WSL clock-skew issue](https://github.com/microsoft/WSL/issues/11790).

## Remaining evidence for the paper

- **A1:** original FP32 subset baseline completed on December 3: class-mean 3D IoU AUC50 **28.6857%**, 37 frames / 186 objects, zero exclusions, batch 1, seed 0, TF32 off. This is a two-scene subset, not the 872-object T4 set. Batched MoE also achieved **28.6857%**, a **0.0000 percentage-point difference**, with 186 evaluated and zero excluded. Per-object pose/size comparisons pass rtol=1e-4, atol=1e-5; all eight MoE modules executed 186 times. GPU energy remains pending. Combined RADIO FP32 + MoE now also achieves 28.6857% on all 186 objects, with zero exclusions, passing strict pose/size diagnostics and verified adapter execution. The accuracy evaluator disables shape reconstruction; do not confuse its scope with pose-plus-shape latency.
- **A2:** true per-frame batching study at capacities 1/2/4/8/16. Record actual objects per call, throughput, full-frame completion latency, and J/object. Record OOM or unsupported cases rather than fabricated results.
- **A3:** cumulative comparison including GPU preprocessing and batching, RADIO FP32 throughout, one machine/session, six interleaved repetitions and raw power traces. Existing four-way results are insufficient.
- **Accuracy:** evaluate the final accepted configuration too; numerical agreement on the example does not replace held-out evaluation.
- **Energy:** absent or invalid readings remain unavailable. Report GPU-only energy as GPU energy, not total system energy; CUDA timing does not repair bad power timestamps.
- **YOLO:** omit the NMS-share claim unless the Ultralytics/trtexec discrepancy is resolved under matched measurement scopes.

No paper anonymity claim is made for the full repository: its README, paths, metadata and Git history identify its authors. B should use approved, anonymized numerical summaries and independently written paper text, not raw files or repository links.

## B can update now

- Table 1: RTX 5060 laptop configuration above; keep T4 experiments separately identified.
- Section 3.4: dense batched expert implementation, unchanged routing, example equivalence, and +256.375 MiB packed weights. Avoid an unverified exact count of removed synchronizations.
- Accuracy table: original/MoE/combined **28.6857 / 28.6857 / 28.6857%** on **37 frames / 186 objects**, FP32, zero exclusions. Mark the two-scene pose/size-only scope.
- Timing table: retain **120.75 -> 67.06 ms, 1.80x**, explicitly provisional; do not use the larger 1.85x run.
- Keep energy, batching and final cumulative ablation entries pending. No energy savings, full-test accuracy, or accepted laptop RADIO FP16 claim yet.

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

## Latest: combined accuracy verified; batching next

December 3 combined RADIO FP32 + MoE accuracy completed: **28.6856725% AUC50**, original **28.6856725%**, delta **0.0000 percentage points**. All 186 objects evaluated, zero exclusions, strict pose/size diagnostics pass. RADIO and each of eight MoE modules execute on every object. Raw arrays and provenance were independently checked locally. This supersedes earlier combined-accuracy-pending statements in this historical handoff; it does not validate shape reconstruction, full ROPE coverage, energy or a new runtime.

Original/MoE batching correctness preflight is prepared, GPU run pending. There are 18 frames containing four objects and 19 containing six; same-frame capacities 8/16 cannot yield actual full batches. Final scaling claims must report occupancy or use a suitable larger dataset. Batch-capable TensorRT, GPU outlier filtering and cumulative timing remain unfinished. Energy does not block this correctness/performance work.

## December 4 update: original/MoE batching verified

All ten original/MoE preflight passes succeeded on the 186 objects. Actual batches 1/2/4/6 meet unchanged strict pose/size tolerances; all module call counts match. No OOM. Peak Torch allocation at actual batch 6 is 1,921.6 MiB original and 2,179.6 MiB with MoE (PyTorch RADIO in both). This is batching correctness and preflight memory evidence, not an AUC, timing or energy measurement.

Separate TensorRT RADIO batch engine/runtime integration is now prepared with seven passing CPU tests. The next GPU command builds min/opt/max batches 1/4/6 and validates RADIO-only/combined predictions. Throughput, frame latency, GPU preparation, final cumulative ablation and accepted energy remain pending. No new speedup should be inserted for batching yet.

## December 4 correction after TensorRT batch execution

The new dynamic batch engine built, but validation is REVIEW for two of 186 objects. At new-engine batch 1, maximum differences from original are 0.4701 degrees rotation, 0.00804 mm translation and 0.03711 mm size. Representative RADIO features pass. Capacity-2 MoE also fails strict agreement with RADIO-only for the chess object. Root cause is unresolved; a targeted stage/routing trace is prepared. This supersedes the earlier batch-GPU-validation-pending status, not the accepted old-engine batch-1 accuracy result. No new batching performance or accuracy-loss claim. See the batch validation review.

## December 4, 08:55: targeted trace identifies near-tied expert routing

Run `batch-diagnostic-20261204-085509-494578213`, exit 0, DIAGNOSTICS_COMPLETE_NOT_ACCEPTANCE. All 20 cases pass repeat and hooked-vs-unhooked comparisons; all available saved-run reproduction checks pass. Recomputed 40 repeat/hook checks and 18 stage comparisons from raw arrays. Source copies match. Essential predictions and summaries archived; large stage tensors remain local with a hash index.

Chess object 12: in the fourth MoE block (index 3), token 3 changes selected experts from **2+4** (PyTorch and old accepted engine) to **2+7** (new engine). Original probability boundary gap is 2.5332e-7, new gap 2.9802e-8. The MoE input relative L2 difference is only 6.35e-7, but its output relative difference jumps to 0.06624. A later block also changes a route, and final rotation differs by about 0.47 degrees. With batched MoE at capacity 2 the scores tie exactly and select 2+4 again, reproducing the previously observed return toward the PyTorch prediction. This trace supports near-tied routing as the amplification mechanism; it does not identify which TensorRT kernel introduced the initial small perturbation.

Cake object 137: no selected expert-set changes, only approximately 0.001646 degrees rotation difference at batch 1. Treat this separately from the chess object's route switch.

REVIEW stays intact. There is no new AUC or timing result. The accepted old-engine batch-1 result remains distinct. Next assess actual dataset AUC from the saved predictions and consider numerically closer engine execution; do not silently alter routing or relax thresholds to force a pass.


## December 4 saved batching accuracy

Step 31 completed, exit 0: all ten configurations evaluate 186 objects with zero exclusions. Original per-object metrics reproduce exactly. AUC50 is unchanged at 28.6856725% for capacities 1/2/8/16; capacity 4 is 28.7014620% (+0.0157895 percentage points), for both RADIO and RADIO+MoE. No aggregate accuracy drop observed on this subset. The small increase comes from one flashlight object whose IoU changes disproportionately to its tiny prediction perturbation; investigate metric sensitivity and do not claim improved accuracy. Numerical REVIEW remains, and there is no new speedup or energy measurement. See `batch_validation_review.md` and run `batch-saved-accuracy-20261204-092654-753891507`. Next: inspect the IoU discontinuity before final performance conclusions.
