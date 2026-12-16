# Current bottlenecks and next experiment

## Latest detailed profile: December 2, 21:45

[Run artifacts](results/radio-moe-ab-20261202-214552-335048992/summary.json) / [preprocessing calls](results/radio-moe-ab-20261202-214552-335048992/preprocess_calls.json) / [trace status](results/radio-moe-ab-20261202-214552-335048992/bottleneck_status.json).

The prepared diagnostic completed, exit 0. Ordinary original/combined means: **121.893/65.890 ms**, median paired speedup **1.853x**. All numerical checks pass, including outputs around detailed profiling. Timing remains REVIEW: five ordinary passes and two component passes disagree on clocks.

| Combined stage | Measured time | Interpretation |
|---|---:|---|
| RADIO | 32.729 ms | 68.4% of 47.824 ms model CUDA-stream time |
| CPU preprocessing | 13.607 ms | Host measurement, separate from CUDA components |
| KDTree query within preprocessing | 6.828 ms/object | Separate 10-call cProfile capture; 49.9% of profiled prepare time |
| MoE | 4.497 ms | CUDA-stream time |
| DGCNN | 3.239 ms | CUDA-stream time |
| Transformer excluding MoE | 2.596 ms | CUDA-stream time |
| Feature lifting | 1.461 ms | CUDA-stream time |
| Decoders | 0.938 ms | CUDA-stream time |

The KDTree row is nested inside preprocessing; do not add it again. Other profiled preprocessing costs per object: validate ~1.313 ms, four crop calls together ~1.114 ms, and `prepare` self time ~2.112 ms. Nested totals overlap.

**Next experiment: exact parallel KDTree query.** The [pinned F2G preprocessing source](https://github.com/jrryzh/F2G-Pose/blob/6141733a61d9a6e764bb0a72d2c5ecde06adc1db/src/f2g_pose/preprocess.py) queries k=51 neighbors for outlier removal. [SciPy 1.15.3](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.spatial.KDTree.query.html) supports parallel queries via `workers` (default 1). Compare 1/2/4 workers without changing eps=0, k, filtering or sampling. Verify exact preprocessed arrays and full model predictions, then measure preprocessing and end-to-end impact. Thread scheduling may offset gains; no speedup is assumed. Replacing KDTree with cKDTree alone is not an established optimization here.

**RADIO diagnosis is incomplete:** CUPTI reports `CUPTI_ERROR_INVALID_DEVICE`, and the saved trace has zero CUDA events despite its cpu-cuda filename. CUDA-event component timing still works. Large CPU `aten::copy_` time may include waiting for earlier GPU work; it does not identify kernel or transfer bandwidth costs. Restore CUDA activity tracing before attributing the RADIO cost to specific kernels. No driver/clock changes were made.

Prediction archive, measured implementation hashes, and profiler hash were checked; per-pass JSON means reproduce summary. Raw prediction comparisons and timing CSVs were not independently rerun in this review. `review.json` records this scope. The implementation remains the teammate's TensorRT RADIO FP32 plus our dense batched MoE, using original CPU preprocessing.

## Earlier profile and preparation (December 2, 20:52)

Source: [latest component profile](results/radio-moe-ab-20261202-205253-839950925/component_comparison.json), December 2, RTX 5060 Laptop, combined TensorRT RADIO FP32 + batched MoE. These are existing measurements; the subsequent detailed profile is reported above. Absolute timing and speedup remain provisional because host-clock disagreement occurs in this session, including while idle.

## Where time goes

Model CUDA-stream time: **46.259 ms**. The combined instrumented prediction takes **64.602 ms**; ordinary prediction averages **67.055 ms** in separate passes. Do not subtract unrelated passes to infer a hidden stage cost.

| GPU model stage | Mean ms | Share of model stream time |
|---|---:|---:|
| RADIO | 32.007 | 69.2% |
| MoE | 4.220 | 9.1% |
| DGCNN | 3.029 | 6.5% |
| Transformer excluding MoE | 2.441 | 5.3% |
| Other model work | 2.293 | 5.0% |
| Feature lifting | 1.417 | 3.1% |
| Decoders | 0.852 | 1.8% |

CPU preprocessing averages **12.989 ms**. Upload host time is 1.399 ms and decode host time is 1.344 ms. Host timers include submission/waiting; CPU and GPU intervals overlap, so these are not an additive latency budget. RADIO remains the biggest model stage, and preprocessing warrants deeper CPU profiling before further micro-optimizations.

## Candidate optimizations, in priority order

| Target | Evidence | Next investigation | Acceptance requirement |
|---|---|---|---|
| RADIO runtime / stream overhead | 32.007 ms; TensorRT emits a default-stream synchronization warning | Inspect GPU activity and CPU launch/wait time; then test a non-default-stream implementation with explicit dependencies if overhead is significant | Verify custom CUDA stream correctness and prediction agreement; compare under the same precision |
| CPU preprocessing | 12.989 ms, broadly unchanged by RADIO/MoE changes | Use cProfile to identify costly preprocessing calls before choosing vectorization, reduced allocations, or GPU preprocessing | Preserve crop, coordinate, depth and sampling semantics; include transfers in measurement |
| RADIO compute precision | FP32 dominates model time; earlier all-FP16 run failed shape validation | Only after diagnosis, test selective precision as a distinct variant if compute dominates | Retain numerical limits; evaluate held-out pose/shape quality before accepting reduced precision |
| MoE sparse dispatch | Dense batched code computes every expert despite top-k routing; current MoE is 4.220 ms | Inspect matrix-multiply versus gather/launch costs before building grouped sparse execution | Strict original-output checks; dispatch overhead and memory must be measured |
| DGCNN / remaining Transformer | 3.029 / 2.441 ms | Rank expensive operators after the larger stages | Measure any improvement against the combined version, not only the original |

These are hypotheses, not measured speedups. The existing MoE already gives a large component improvement. Even eliminating its current 4.220 ms entirely would reduce the 46.259 ms model stream interval by only about 9.1%, under a simple unchanged-other-work assumption; this is a diagnostic bound, not an end-to-end prediction.

The default-stream warning alone does not establish how much time is recoverable. The current adapter allocates/binds outputs on each call and executes on the current PyTorch stream; profiling must establish whether allocation, synchronization, or actual kernels dominate. No stream or precision behavior has been changed by this profiling addition.

## Repeat the detailed diagnostic if needed

From this repository in the already prepared Ubuntu environment, with `F2G_TEAMMATE_SOURCE` set as in the README:

```bash
F2G_PROFILE_DETAILS=1 F2G_RADIO_MODE=fp32 bash scripts/run_f2g_radio_moe.sh
```

All existing validation and four-way measurements run first. After the combined component pass, the new wrapper records 10 preprocessing calls with cProfile and a separate 3-prediction CPU/CUDA trace. Extra diagnostic execution is excluded from ordinary and component latency statistics. Numerical outputs are compared before/after profiling.

Inspect `bottleneck_status.json`, `preprocess-cumulative.txt`, `preprocess-self.txt`, `preprocess_calls.json`, `operators-*.txt` and `trace-*.json` in the copied run folder. CPU cumulative times cover all profiled calls and nest within one another; do not sum the rows or interpret them as clean per-object latency. CUDA traces require functioning profiler support; missing CUDA events are explicitly reported and do not mean the GPU was idle. A failed GPU trace attempts CPU-only tracing. No TensorRT layer-level attribution is promised by this trace.

The [PyTorch 2.7 profiler documentation](https://docs.pytorch.org/docs/2.7/profiler.html) describes operator/activity traces and the overhead of shape recording. Profiler runs are diagnostic and remain separate from benchmark measurements.

Implementation: [profile wrapper](scripts/profile_f2g_bottlenecks.py). Four new CPU checks cover hook isolation, restoration, numerical guards and unavailable tracing; they do not validate GPU execution. The measured adapter/model scripts remain byte-for-byte unchanged, preserving engine cache identity. Clock investigation and held-out accuracy are still pending.
