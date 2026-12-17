# Following the Bottleneck in F2G-Pose: code and results

Code, run scripts and recorded results for the paper

> **Toward Real-Time Drone Perception: Following the Bottleneck in a Foundation-Model 6D Pose Estimator**
> Samir Tamboura, Harshil Jain, Ching-En Kung. National Taiwan University, Parallel Programming (Fall 2026).

We accelerate the F2G-Pose category-level 6D pose estimator on a laptop RTX 5060 GPU by following its bottleneck. The steps are:

- TensorRT compilation of the RADIO ViT-L backbone;
- a synchronization-free batched mixture-of-experts;
- batching the objects of a frame;
- CPU prefetch (pipeline parallelism);
- a mixed FP16/FP32 backbone accepted by a task-level accuracy rule;
- parallel per-object preparation.

On a 186-object ROPE subset this gives 7.3× the original throughput, and 4.1× the original model run in BF16, at equal accuracy.

The YOLO11n detector experiments (Tables 1, 7 and 9 of the paper) are in [`results/yolo-rtx5060/`](../results/yolo-rtx5060/README.md). Below, "companion repository" means the root of this repository; this folder is a copy of the team's F2G_Pose_Accelerate repository, and commands here run from this folder.

## Hardware and environment

Every number in the paper comes from this one machine.

| Component | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB (8,151 MiB reported), 91.8 W power limit |
| CPU | 16 logical cores (`os.cpu_count()`), 8 PyTorch threads |
| OS | Windows host, Ubuntu 22.04 on WSL2 (kernel 6.6.87.2-microsoft-standard-WSL2) |
| NVIDIA driver | 591.91 (Windows) |
| Python | 3.10.12 |
| F2G-Pose stack | PyTorch 2.7.1+cu128, CUDA 12.8 toolkit, TensorRT 10.9.0.34 SDK, ONNX 1.17.0, ONNX Runtime 1.20.1, NumPy, SciPy |
| Precision | FP32 with TF32 disabled, except the reduced-precision backbones (paper Section 4.5) |
| Energy | NVML power sampled and integrated over time; GPU only. The cumulative NVML counter is invalid on this GPU under both WSL2 and native Windows. |

Each run writes `metadata.json`, which holds the exact package versions, checkpoint hashes, GPU name and platform string of that run.

## Setup

These scripts integrate with an existing F2G-Pose installation. They do not modify upstream code or checkpoints, and they include no weights, datasets or engines. Build the TensorRT engines on your own GPU, never copy them from another machine.

1. **F2G-Pose** at revision `6141733a61d9a6e764bb0a72d2c5ecde06adc1db` ([jrryzh/F2G-Pose](https://github.com/jrryzh/F2G-Pose)). Install it into `$F2G_ROOT/.venv` by following its `docs/INSTALL.md`, with two changes: use PyTorch 2.7.1 built for CUDA 12.8 (the RTX 50-series needs CUDA ≥ 12.8), and build its CUDA extensions (`pointnet2_ops`, chamfer) with that toolkit.
2. **RADIO** at revision `fbd19ec1e68483482d7d96a59cb639880a8b33ed` ([NVlabs/RADIO](https://github.com/NVlabs/RADIO)), placed in `$F2G_ROOT/third_party_local/RADIO`.
3. **Weights** in `$F2G_ROOT/weights/`: `f2g-pose.pt` ([HF J3rr1/F2G-Pose](https://huggingface.co/J3rr1/F2G-Pose)) and `radio-v2.5-l_half.pth.tar` ([HF nvidia/RADIO](https://huggingface.co/nvidia/RADIO)). The script `scripts/install_f2g.sh` of the companion repository downloads both and checks their SHA-256.
4. **TensorRT 10.9.0.34 SDK** (tar package), unpacked to `$F2G_TRT_SDK`.
5. **ONNX exporter with eager attention**, from the companion repository at commit `0f0df79dba96d814539da94820a08fd34e6ea0c1`. Export it with `bash scripts/export_f2g_radio_update.sh 0f0df79` and set `F2G_TEAMMATE_SOURCE` to the exported `source/` directory. The fused-attention export loses 11 AUC50 points (paper Section 1).
6. **Data**: the ROPE (Omni6DPose real test) scenes of the labeled two-scene subset (37 frames, 186 objects), installed under F2G-Pose's `examples/rope/`. The companion repository's `pose_inputs/` builds the subset (`rope_tools.py`, `fetch_rope_scenes.py`).

Environment variables used by every runner:

```bash
export F2G_ROOT="$HOME/projects/f2g_pose"            # F2G-Pose checkout with .venv, weights/, third_party_local/RADIO
export F2G_TRT_SDK="$HOME/sdk/TensorRT-10.9.0.34"
export CUDA_HOME=/usr/local/cuda-12.8
export F2G_TEAMMATE_SOURCE=/path/to/f2g-radio-update/0f0df79dba96-XXXX/source
```

Each runner writes to `$F2G_ROOT/outputs/<experiment>-<timestamp>/`. The copies used in the paper are archived in [`results/`](results/). Reading them needs no GPU.

## Reproducing the paper

Every runner first checks that the configuration reproduces previously validated predictions, and only then times it. The runners therefore depend on earlier runs, so run them in this order. Each one takes the earlier output folders through `F2G_ACCURACY_BASELINE`, `F2G_COMBINED_REFERENCE`, `F2G_RADIO_REFERENCE`, `F2G_BATCH_PREFLIGHT`, `F2G_BATCH_CHECK` and `F2G_PRECISION_RUN`. Their defaults point at the folder names of our runs; set them to your own outputs. Timing runners accept `--rounds 1 --sweeps 1` for a quick check.

| Step | Paper | Command | Archived result |
|---|---|---|---|
| 1 | Table 3, Fig. 2 (four-way comparison, components); Appendix D | `F2G_RADIO_MODE=fp32 bash scripts/run_f2g_radio_moe.sh` | `results/radio-moe-ab-20261203-155406-856254026` |
| 2 | Section 4.3 (GPU energy of the batched MoE) | `bash scripts/run_f2g_moe_energy.sh` | `results/moe-energy-20261203-162515-236488413` |
| 3 | Table 5 (accuracy: original, batched MoE, combined) | `bash scripts/run_f2g_accuracy_baseline.sh`, then `bash scripts/run_f2g_accuracy_combined.sh` | `results/accuracy-original-…`, `accuracy-moe-…`, `accuracy-both-…` |
| 4 | Section 4.4 (batching correctness, PyTorch) | `bash scripts/run_f2g_batch_preflight.sh` | `results/batch-preflight-20261203-214306-785801319` |
| 5 | Section 4.4 (dynamic-batch engine, per-object checks) | `bash scripts/run_f2g_radio_batch.sh` | `results/radio-batch-check-20261204-084108-296173264` |
| 6 | Table 5 (batching rows); routing trace; capacity-4 IoU | `bash scripts/run_f2g_saved_batch_accuracy.sh`; `bash scripts/run_f2g_batch_diagnostic.sh`; `bash scripts/run_f2g_iou_check.sh` (CPU) | `results/batch-saved-accuracy-…`, `batch-diagnostic-…`, `iou-check-…` |
| 7 | Fig. 3 (scalability of object batching) | `bash scripts/run_f2g_batch_perf.sh` | `results/batch-perf-20261204-*` |
| 8 | Section 4.4 (CPU prefetch) | `bash scripts/run_f2g_prefetch_perf.sh` | `results/prefetch-perf-20261204-*` |
| 9 | **Table 4** (cumulative FP32 ablation) | `bash scripts/run_f2g_ablation.sh` | `results/a3-ablation-20261204-143935-827615537` |
| 10 | Section 3.3, Table 6 AUC50, Appendix E (build TF32/FP16/mixed engines, accept by the AUC50 rule) | `bash scripts/run_f2g_radio_precision.sh` | `results/radio-precision-20261204-212611-824568460` |
| 11 | **Table 6** (reduced-precision backbone, throughput) | `bash scripts/run_f2g_precision_timing.sh` | `results/precision-ablation-20261204-214004-875736655` |
| 12 | Fig. 4, Appendix E (GPU time per component and precision) | `bash scripts/run_f2g_precision_profile.sh` | `results/precision-profile-20261204-224718-826973206` |
| 13 | **Table 8** (streaming test at fixed camera rates) | `bash scripts/run_f2g_camera_rate.sh` (FP32 rows); `bash scripts/run_f2g_precision_camera.sh` (TF32); `bash scripts/run_f2g_precision_camera_high.sh` (FP16/mixed, 6–13 fps); `bash scripts/run_f2g_parallel_prep_camera.sh` (mixed ± parallel preparation, 10–16 fps) | `results/camera-rate-…`, `precision-camera-…`, `precision-camera-high-…`, `parallel-prep-camera-…` |
| 14 | Appendix E (parallel preparation, throughput) | `bash scripts/run_f2g_parallel_prep_timing.sh` | `results/parallel-prep-ablation-20261204-225112-059641588` |
| 15 | **Table 5**, BF16 row (BF16 baseline accuracy: original model in BF16 autocast, AUC50 28.71%) | `F2G_ACCURACY_VARIANT=original F2G_ACCURACY_PRECISION=bf16 bash scripts/run_f2g_accuracy_baseline.sh` | `results/accuracy-original-bf16-20261209-191211-109316971` |
| 16 | **Table 6**, BF16 row (one-session timing incl. BF16 original C12, mixed-RADIO-only C13, + sparse MoE C14; "4.1× vs BF16") | `bash scripts/run_f2g_sparse_timing.sh` (C0 C5 C9 C12 C13 C14); `bash scripts/run_f2g_rebuttal_timing.sh` (without C14) | `results/sparse-ablation-20261209-212013-299400434`, `rebuttal-ablation-20261209-192935-935102313` |
| 17 | Rebuttal (headroom probes: sparse MoE, TensorRT side stream, two-stream overlap; diagnostic) | `bash scripts/run_f2g_gpu_headroom.sh` | `results/gpu-headroom-20261209-205147-303594257` |
| 18 | Rebuttal (roofline: measured ceilings, FLOPs per component, figure) | `bash scripts/run_f2g_roofline.sh`, then `python scripts/plot_f2g_roofline.py` (CPU) | `results/roofline-20261209-215019-178993159` (`roofline.pdf`), FP16 roof in `graphs-roof-20261210-151338-421771036` |
| 19 | Rebuttal (CUDA Graphs after RADIO, capture-safe `index_points`; 1.03–1.05×, identical outputs; diagnostic) | `bash scripts/run_f2g_graphs_roof.sh --skip-roof` | `results/graphs-roof-20261210-153735-600867086` |

Steps 15–19 are the rebuttal experiments (details in [optimization_record.md](optimization_record.md), I15–I19); runs `rebuttal-ablation-20261209-191232/191354/191411` are invalid and kept only as a record.

Each result folder contains `summary.txt` (a readable table), `summary.json`, the per-round CSVs, `correctness.json`, `console.log`, `metadata.json`, and a copy of the scripts that produced it.

### Measurement protocol in brief

- **Subset:** 186 objects in 37 frames, pose and size only.
- **Rounds:** rotated in a cyclic Latin square, with one warm-up sweep and two measured sweeps per round.
- **Speedups:** medians of same-round ratios. The rounds measure run-to-run variance on the same objects, not dataset variance.
- **Checks:** before timing, each configuration must reproduce validated predictions. Host-clock checks run throughout each session.

Details are in the paper's Section 3.8 and Appendix A.

### CPU unit tests

```bash
python scripts/test_f2g_radio_moe.py
python scripts/test_f2g_ablation.py
python scripts/test_f2g_radio_precision.py
# in the F2G-Pose environment:
python scripts/test_f2g_moe_batched.py
python scripts/test_f2g_moe_sparse.py
```

## Code map

| File | Role |
|---|---|
| `f2g_moe_batched.py` | Synchronization-free batched MoE: stacked expert weights, batched contractions, the same top-2 routing, FP32 |
| `f2g_radio_trt.py`, `build_f2g_radio_engine.py` | TensorRT RADIO backbone (layers 8/16/23), built in an isolated process |
| `f2g_radio_batch.py`, `build_f2g_radio_batch.py` | Dynamic-batch (1/4/6) backbone engine for object batching |
| `f2g_radio_precision.py`, `build_/predict_/evaluate_f2g_radio_precision.py` | TF32, FP16 and mixed FP16/FP32 engines; mixed pins 72 normalization, softmax and reduction layers to FP32 |
| `f2g_frame_batches.py`, `f2g_batch_perf.py` | Batching the objects of a frame |
| `f2g_pipeline_perf.py` | CPU prefetch pipeline (bounded queue, thread or process worker) and parallel per-object preparation |
| `f2g_ablation.py`, `benchmark_f2g_ablation.py` | Single-session cumulative ablation (Latin-square rounds) |
| `f2g_moe_sparse.py` | Sparse top-2 MoE: tokens sorted by expert, one GEMM per expert, one host sync per block (C14) |
| `probe_f2g_gpu_headroom.py`, `probe_f2g_roofline.py`, `plot_f2g_roofline.py` | Rebuttal headroom probes and roofline |
| `probe_f2g_graphs_roof.py`, `f2g_capture_safe.py` | CUDA Graph capture after RADIO; device-side batch index for upstream `index_points` |
| `f2g_camera_rate.py`, `benchmark_f2g_camera_rate.py` | Streaming test with a paced feeder at fixed camera rates |
| `profile_f2g_original.py`, `profile_f2g_bottlenecks.py`, `profile_f2g_precision_components.py` | Stage and component profiles (CUDA events) |
| `f2g_energy.py`, `run_f2g_moe_energy.py`, `check_gpu_energy.py` | NVML power traces and checks of the energy sensors |
| `check_f2g_clocks.py`, `check_f2g_clock_host.py` | Clock checks on WSL2 and the Windows host |

The full development history (decisions, failed attempts, reruns) is in [LAB_NOTES.md](LAB_NOTES.md) and [optimization_record.md](optimization_record.md).

## Third-party code and licenses

F2G-Pose, RADIO, TensorRT and the ROPE / Omni6DPose data belong to their authors and are used under their own licenses. This folder contains our integration and benchmark code and the recorded results. The `upstream_source/` folders inside the accuracy results are snapshots of the F2G-Pose source used for those runs, redistributed under Apache-2.0 ([LICENSE-F2G-Pose](LICENSE-F2G-Pose)).
