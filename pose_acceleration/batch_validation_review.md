# TensorRT batching validation review - December 4

Run `radio-batch-check-20261204-084108-296173264`: engine build completed; validator exited 1, **REVIEW retained**. This is a new dynamic batch 1/4/6 FP32 engine, separate from the accepted batch-1 engine.

- All 13 representative per-object RADIO feature checks across actual batches 1/2/4/6 pass. Minimum cosine approximately 0.999999999978; maximum relative L2 approximately 6.57e-6. These feature samples do not cover every object.
- All ten RADIO-only/combined configurations process 186 objects. Their per-module and RADIO call counts match the frame plans. Recomputed all 35 strict comparison reports; 21 fail. Failures involve manifest indices **12** (`real-chess_001`, frame `000000/000150_`) and **137** (`real-cake_002`, frame `000241/000500_`).
- The new engine already differs from PyTorch at batch 1. Maximum differences there: **0.470076 degrees rotation, 0.008036 mm translation, 0.037111 mm size**; all maxima occur at index 12. Affine maximum absolute difference 0.007981 mixes rotation and translation units and must not be labeled millimeters.
- RADIO-only predictions at larger capacities strictly match this new engine's batch-1 predictions. This points away from batch aggregation alone as the explanation, without proving the root cause.
- At capacity 2, adding batched MoE changes index 12 back toward the corresponding PyTorch-MoE prediction, but fails strict comparison with RADIO-only and with the new combined batch-1 output. The original-reference comparison still flags index 137. Thus MoE equivalence for the old inputs does not automatically establish equivalence for these newly perturbed inputs.

Small RADIO changes amplified at a discrete expert-routing boundary are a plausible hypothesis, not a finding. The next targeted trace compares the two objects with PyTorch, old accepted TensorRT and new TensorRT, with/without MoE. It captures stage arrays and expert-set choices plus selection-boundary margins. Repeated and hooked/unhooked outputs must be checked before interpreting the trace. No routing is forced or math replaced.

Do not relax tolerances, declare a dataset accuracy drop, claim a batch speedup, or advance this candidate to final timing yet. AUC has not been recomputed for the new engine. The previous batch-1 combined AUC50 28.6857% remains a distinct validated result. Energy remains unavailable.

Prepared command: `bash scripts/run_f2g_batch_diagnostic.sh` (laptop defaults; no rebuild). Five CPU tests and Python/Bash checks pass; GPU diagnosis pending. Original failed summary, predictions, engine identity, source copies and local review are archived under `results/`. Large raw feature tensors remain in the local run folder; `large_artifacts.json` records their paths, sizes and hashes instead of adding them to Git.

## December 4, 08:55: targeted trace identifies near-tied expert routing

Run `batch-diagnostic-20261204-085509-494578213`, exit 0, DIAGNOSTICS_COMPLETE_NOT_ACCEPTANCE. All 20 cases pass repeat and hooked-vs-unhooked comparisons; all available saved-run reproduction checks pass. Recomputed 40 repeat/hook checks and 18 stage comparisons from raw arrays. Source copies match. Essential predictions and summaries archived; large stage tensors remain local with a hash index.

Chess object 12: in the fourth MoE block (index 3), token 3 changes selected experts from **2+4** (PyTorch and old accepted engine) to **2+7** (new engine). Original probability boundary gap is 2.5332e-7, new gap 2.9802e-8. The MoE input relative L2 difference is only 6.35e-7, but its output relative difference jumps to 0.06624. A later block also changes a route, and final rotation differs by about 0.47 degrees. With batched MoE at capacity 2 the scores tie exactly and select 2+4 again, reproducing the previously observed return toward the PyTorch prediction. This trace supports near-tied routing as the amplification mechanism; it does not identify which TensorRT kernel introduced the initial small perturbation.

Cake object 137: no selected expert-set changes, only approximately 0.001646 degrees rotation difference at batch 1. Treat this separately from the chess object's route switch.

REVIEW stays intact. There is no new AUC or timing result. The accepted old-engine batch-1 result remains distinct. Next assess actual dataset AUC from the saved predictions and consider numerically closer engine execution; do not silently alter routing or relax thresholds to force a pass.

## December 4, 09:26: saved-prediction accuracy measured

Run `batch-saved-accuracy-20261204-092654-753891507`, exit 0, ACCURACY_MEASURED_NOT_ACCEPTANCE. Original per-object IoU, symmetry-aware rotation error and translation error reproduce exactly. All ten configurations evaluate the same 186 objects, with zero exclusions. Local review verified 204 available input hashes, the evaluator source copy, and all saved aggregate metrics/per-object deltas. Official cutoop calculations ran in Ubuntu; local review recomputed aggregation, not cutoop geometry. Metadata was hash-checked in Ubuntu and is not available locally.

| Capacity | RADIO AUC50 (%) | RADIO + MoE AUC50 (%) | Difference from original (percentage points) |
| --- | ---: | ---: | ---: |
| 1 | 28.6856725 | 28.6856725 | 0 |
| 2 | 28.6856725 | 28.6856725 | 0 |
| 4 | 28.7014620 | 28.7014620 | +0.0157895 |
| 8 | 28.6856725 | 28.6856725 | 0 |
| 16 | 28.6856725 | 28.6856725 | 0 |

No aggregate AUC50 decrease was observed on this subset. Capacity 8/16 still means actual batches of at most six. This does not establish exact numerical equivalence or generalization to full ROPE.

The capacity-4 increase is confined to class 50 (flashlight), driven by index 80, `real-flash_light_003`, frame `000241/000050_`: IoU changes from 0.6717361051 to 0.6833402442. Compared with capacity 1, the maximum affine entry difference is only 3.7625e-7 and size difference 2.9802e-8 meters. This suggests sensitivity in metric computation; its cause has not been established. Do not present the increase as an optimization benefit. Next inspect/replay the official IoU computation for this object. Keep the routing-related numerical REVIEW, previous accepted engine, and final timing status separate.

## December 4, 15:36: flashlight IoU jump explained (metric sensitivity)

Run `iou-check-20261204-153635-097261872`, exit 0, CPU only, official `cutoop` 0.1.0 criterion; saved IoU values reproduce exactly for both objects.

| | Object 80, flashlight | Object 12, chess (control) |
|---|---|---|
| Symmetry | any rotation about y | any rotation about y |
| Predicted y axis vs ground-truth y axis | 179.7 degrees (reversed) | 10.9 degrees |
| Prediction change, capacity 1 -> 4 | 3.4e-5 degrees | 4.2e-5 degrees |
| Change after symmetry calibration | 3.6 degrees (about 100,000x amplified) | 4.2e-5 degrees (1.0x) |
| IoU on the path between the two predictions | jumps 0.6717 -> 0.6833 (3 steps > 1e-3) | smooth (largest step 6e-8) |
| IoU under 200 random rotations of 1e-6 rad | flips between 0.6717 and 0.6833 (std 0.0033) | stable (range 8e-7) |

Mechanism: with the predicted symmetry axis almost exactly reversed, the symmetric rotation that best matches the ground truth is ill-conditioned, so a negligible prediction change selects a calibrated box rotated by several degrees, and its IoU. The +0.0158 percentage-point AUC50 at capacity 4 is therefore **metric sensitivity, not an accuracy gain**; report capacity-4 AUC50 as unchanged within this sensitivity. The batch engine's separate numerical REVIEW (objects 12/137) is unaffected by this finding.
