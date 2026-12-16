# A execution plan

Updated December 4, 2026. The user now explicitly prioritizes **concurrent clock check -> combined accuracy -> batching and final ablation**, proceeding while energy is unresolved. Concurrent clock evidence exists for the MoE workload; combined accuracy now matches original at 28.6857% AUC50 on all 186 objects. Original/MoE same-frame batching now passes all ten GPU checks. The separate TensorRT batch engine builds, but pose/size validation is REVIEW for two objects. Step 30 identifies a near-tied expert selection flip as the main amplification mechanism; assess actual AUC impact before advancing this candidate to timing. Keep A1/A2/A3 energy deliverables pending while implementing and measuring their correctness/performance portions. The earlier Wednesday milestones refer to December 2; unfinished items remain pending, not retroactively complete. Defer unrelated optional work.

| Task | Current status | Deliverable / recipient |
|---|---|---|
| A4 platform | RTX 5060 laptop selected; handoff prepared | Platform/configuration to B for Table 1 and T4-text revision |
| A0 timing | Four-way internal checks pass; later MoE energy workload has 661 seconds of concurrent Windows-reference agreement, all 65 windows passing. Separate initial control has one 51.9-second pause | Provide scoped timing justification; do not retroactively validate old runs or erase the pause |
| A1 batched MoE | Code/equivalence/subset AUC50 done (both 28.6857%); first energy run REVIEW: counter/power disagree 71-177x | Resolve telemetry validity before energy claims; energy + AUC50 to B, section 3.4 and Tables 2-4 |
| Combined accuracy | Completed: original/combined 28.6857%, delta 0 pp, zero exclusions, strict pose/size checks pass | Raw predictions and all 186 calls per adapter verified; ready for B |
| A2 scalability | Original/MoE batching passes all ten GPU checks, actual batches 1/2/4/6. Separate RADIO batch engine built; pose/size checks REVIEW at indices 12/137. Targeted diagnostic complete: near-tied expert switch on chess object; no AUC50 decrease. **Latency/throughput measured (I05):** whole-frame batching 18.78 objects/s, 1.12x over accepted batch-1 combined, 2.13x over original; frame latency 301 -> 268 ms; per-object wait 214 -> 279 ms | Done except energy; actual batches only up to 6 in this subset; engine numerical REVIEW remains |
| A3 cumulative ablation | GPU prep, batching and six-condition scheduling need integration; performance work can proceed without energy | Six-repeat performance CSV; validated power traces remain separately pending |
| YOLO gap | Optional; compare matched scopes before attribution | Resolve 0.85 vs 1.57 ms or drop NMS-share claim |
| A5 pipeline | Only after A1-A3 are complete by Thursday evening | CPU/GPU pipeline, detector+pose chain, fusion/DGCNN timing |

[Ready handoff for B](handoff_for_B.md). Prepared files are not evidence that B has received them. Deliver each completed result without waiting for the remaining tasks.

## Reference and measurement rules

- Freeze the December 2, 20:52 repeat as the provisional reference: 120.751 -> 67.055 ms, 1.804x. Later 1.853x profiling results remain in the log, not the paper reference.
- Use RADIO TensorRT FP32. Keep model/input/protocol and original-vs-optimized comparisons on the same device. Build engines on that device.
- Preserve existing numerical limits and failed runs. No blanket FP16 acceptance or laptop AUC50 from T4 data.
- CUDA-event fallback is GPU-stream timing only. Final frame latency and power integration need a defensible timebase; keep unavailable metrics unavailable.
- Use the same labeled objects and protocol across A1-A3; retain manifest hash, selection, exclusions, failed cases, versions and seed policy. The bundled one-object example is only a smoke test.

## Code audit and concrete work remaining

| Area | Existing implementation | Required change |
|---|---|---|
| MoE | Our reversible dense-batched adapter, validated on actual model inputs | Completed in the official evaluator on 186 objects: same AUC50 and strict pose/size agreement; energy remains pending |
| Accuracy | Original, MoE and both completed on the same 186 objects, each AUC50 28.6857%; teammate CLI unchanged | Combined saved predictions/provenance/audits verified; evaluate the final batching/prep version after integration |
| Energy | New runner completed four original/MoE pairs with saved traces and concurrent host clocks. Power-integral means 8.250 -> 7.900 J/object, diagnostic only | Native Windows NVML and NVIDIA CLI also fail; fresh handles do not fix counter. Accepted ratios withheld. Validate RTX 4060 PC telemetry before a workload, or repair laptop telemetry. Labeled-subset energy pending |
| GPU prep | `pose_prep.py` moves only the outlier-neighbor computation to the GPU; crops/other preprocessing stay on CPU | Check selected pixels, point arrays and full predictions; time transfers as well as computation. Label this GPU outlier filtering, not all-GPU preprocessing |
| RADIO batching | Separate FP32 min/opt/max 1/4/6 engine built; representative features pass but pose/size checks fail on two objects | Run step 30: compare PyTorch, accepted batch-1 engine and new engine, stage outputs and expert routing; preserve REVIEW and existing caches |
| Frame batching | `batch-preflight-20261203-214306-785801319` passes original/MoE checks across all capacities; outputs and audits verified | Validate TensorRT integration next, then implement performance measurements and final accuracy evaluation |
| Scheduling | Existing harness has four variants with a four-round balanced schedule | Add six-condition schedule; `--rounds 6` alone on the existing four-condition schedule is insufficient |

Inspected teammate snapshot: `b82bffdf69b71712cc02c4ddb7329ffb739d4d5a`. Relative to the integrated `0f0df79dba96d814539da94820a08fd34e6ea0c1`, the RADIO exporter and GPU preprocessing file are unchanged; energy and evaluator code differ. The inspected new snapshot does not implement the MoE/per-frame CLI switches proposed in its docs. No newer snapshot has been automatically integrated.

## A2 protocol to settle before implementation

Implementation assumption for the requested batching work: batch size is a maximum number of objects per GPU call, drawn from the same frame. Split crowded frames into consecutive chunks; do not merge different frames. Time completion of all objects in the frame. Report both configured capacity and actual batch-size distribution, because frames may contain fewer than 16 objects. Keep this convention explicit in exports; it differs from the teammate's whole-frame-only proposal.

The actual fixed manifest contains 18 frames with four objects and 19 with six. Capacity 4 gives 56 calls (37 batches of four, 19 of two); capacities 8 and 16 each give 37 calls (18 batches of four, 19 of six). These are not actual batch-8/16 measurements. Obtain denser frames for that claim, or clearly separate a synthetic microbenchmark. Prepared step 28 uses PyTorch RADIO to validate original/MoE batching before any new TensorRT build; it makes no latency or energy claim.

Do not duplicate an object or combine unrelated frames merely to fill a batch. A synthetic fixed-size microbenchmark, if useful, must be reported separately. J/object is measured energy divided by actual completed objects; amortized frame latency/object is not an individual object's response latency. Batches that exceed memory capacity are explicit unsupported/OOM observations.

## A3 proposed cumulative conditions

To follow B's cumulative order while retaining a direct MoE-only comparison, use:

| ID | Configuration |
|---|---|
| C0 | Original model + CPU preprocessing, batch 1 |
| C1 | C0 + GPU outlier filtering |
| C2 | C1 + TensorRT RADIO FP32 |
| C3 | C2 + batched MoE |
| C4 | C3 + per-frame batching (capacity recorded) |
| C5 | C0 + batched MoE only (auxiliary A1 comparison) |

Six repetitions per condition, interleaved in a six-condition Williams schedule. Candidate first order: `0,1,5,2,4,3`; add one modulo six for each subsequent round. This balances position and directed neighboring conditions. Preserve one machine/session, workload, warmup, timing scope, seed policy and power policy. Save every round and its trace; no post-hoc deletion of slow or flagged runs. If the condition set changes, regenerate and validate the schedule rather than reusing this order blindly.

This schedule and integrations are a specification, **not yet implemented or GPU-tested**. Do not start the longest measurement until accuracy checks, batch support, dataset scope and the timing/energy acceptance policy are settled. Record outputs as available even if energy remains invalid; do not label A1-A3 complete when required deliverables are absent.

## Required inputs / execution access

The two-scene ROPE subset is downloaded and hash-verified: 37 frames / 186 objects, with metadata and manifest in the teammate checkout. The original FP32 evaluation completed with zero exclusions and AUC50 28.6856725%. The batched MoE evaluation also completed: AUC50 28.6856725%, zero exclusions, strict per-object pose/size agreement. All eight MoE modules executed 186 times each. It is not the 10-scene / 185-frame / 872-object T4 set; evaluating that larger set remains separate.

WSL access from this editing session still returns E_ACCESSDENIED. GPU commands must currently run in the user's Ubuntu terminal. This does not prevent preparing/reviewing code or documenting completed evidence, but actual GPU measurements cannot be claimed from local CPU tests.

## Latest batching evidence and next command

December 3 original/MoE GPU preflight: all ten passes succeed, no OOM, original batch 1 exactly reproduces the saved original reference. All strict pose/size checks pass rtol=1e-4, atol=1e-5. Peak Torch allocated memory at actual batch 6: original 1,921.6 MiB, MoE 2,179.6 MiB. These are preflight allocations, not full-system or TensorRT memory and not a speedup measurement.

December 4 preparation: `run_f2g_radio_batch.sh` builds a separate RADIO FP32 dynamic engine (min/opt/max 1/4/6, workspace 2 GiB) in an isolated process, then validates real feature batches and all 186 pose/size predictions with/without MoE. Seven new CPU tests pass; actual GPU execution pending. No package installation, export rerun or change to the accepted batch-1 adapter. Subsequent throughput/frame latency, GPU outlier filtering and cumulative ablation remain unfinished; energy is unavailable.

## Current blocker: new TensorRT engine numerical divergence

Step 29 built the engine successfully but exited 1. All ten configurations retain REVIEW; failed strict fields are confined to objects 12/137. The new engine differs even at batch 1 (maximum 0.4701 degrees, 0.00804 mm translation, 0.03711 mm size). MoE-vs-RADIO strict agreement also fails for index 12 at capacity 2. Routing sensitivity is a hypothesis to trace, not an established cause or measured AUC loss. See [batch validation review](batch_validation_review.md).

Step 30 targeted diagnostic is prepared, five CPU tests pass, GPU run pending. It does not rebuild engines or change thresholds. Final timing/GPU-prep ablation remains pending until correctness is resolved; the prior accepted batch-1 accuracy result remains valid for its original engine.

Step 30 now completed (08:55): all repeat/hook checks pass. Chess object 12 flips experts 2+4 to 2+7 in MoE block index 3; input relative error 6.35e-7 grows to 0.0662 at its output. Cake object 137 has only small numerical drift, no route-set changes. The accepted old engine retains the original routes. Dataset AUC impact and a candidate resolution remain pending; no timing acceptance or gate relaxation.

Step 31 prepared: `bash scripts/run_f2g_saved_batch_accuracy.sh` re-evaluates the ten saved candidate prediction files on CPU with official symmetry-aware metrics. It verifies the original per-object criteria and aggregate metrics before evaluating candidates; no inference or engine build. Four CPU safeguard tests pass, and all ten saved prediction files pass local identity/shape/finite-value checks. Actual metric execution is pending in the Ubuntu environment, where cutoop is installed. This reports AUC50 and per-object error changes; numerical REVIEW remains separate and unchanged. Full command is in workspace `f2g_command.md`, section 31.


## December 4 saved batching accuracy

Step 31 completed, exit 0: all ten configurations evaluate 186 objects with zero exclusions. Original per-object metrics reproduce exactly. AUC50 is unchanged at 28.6856725% for capacities 1/2/8/16; capacity 4 is 28.7014620% (+0.0157895 percentage points), for both RADIO and RADIO+MoE. No aggregate accuracy drop observed on this subset. The small increase comes from one flashlight object whose IoU changes disproportionately to its tiny prediction perturbation; investigate metric sensitivity and do not claim improved accuracy. Numerical REVIEW remains, and there is no new speedup or energy measurement. See `batch_validation_review.md` and run `batch-saved-accuracy-20261204-092654-753891507`. Next: inspect the IoU discontinuity before final performance conclusions.
