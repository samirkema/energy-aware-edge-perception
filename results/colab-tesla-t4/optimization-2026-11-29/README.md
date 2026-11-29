# F2G-Pose optimization test — Colab Tesla T4, 2026-11-29

Results of `notebooks/colab_f2g_optimization.ipynb`, copied from Drive (`edge-perception/results-f2g-tesla-t4/optimization-2026-11-29_1312/`). One session, one GPU. Speed runs were interleaved: 3 rounds × 2 runs per configuration, 500 objects per run after 30 warm-up objects, 30 s cooldown.

| Name | Configuration |
|---|---|
| `baseline` | FP32, CPU pre-processing, RADIO in PyTorch |
| `optimized` | FP32, outlier filter on the GPU, RADIO as a TensorRT FP16 engine |
| `optimized-fp16` | the same, plus FP16 autocast for DGCNN, the MoE transformer and the heads |

## Speed and energy (6 runs each, Welch t-test against the baseline)

| | Baseline | Optimized | Optimized-fp16 |
|---|---|---|---|
| End-to-end latency (ms) | 152.9 ± 1.6 | **66.9 ± 1.2** (×2.28, p = 3e-15) | 76.2 ± 0.9 (×2.01) |
| p95 latency (ms) | 185.6 | 95.2 | 111.6 |
| Objects/s | 6.5 | **14.9** | 13.1 |
| Pre-processing (ms) | 31.7 | 18.5 | 18.9 |
| RADIO (ms) | 78.8 | **11.5** (×6.8) | 12.7 |
| MoE transformer (ms) | 26.6 | 24.3 | 31.1 (slower with FP16 autocast) |
| DGCNN (ms) | 5.6 | 3.6 | 3.7 |
| GPU energy per object (J) | 9.73 | **3.93** (−60 %) | 3.61 (−63 %) |
| Mean GPU power (W) | 63.0 | 58.8 | 47.4 |
| Peak GPU memory (MB) | 1650 | 427 | 551 |

Amdahl: RADIO is 52 % of the baseline time; its ×6.8 speed-up alone predicts ×1.79 end to end. The measured ×2.28 also includes the GPU pre-processing (−13 ms).

## Accuracy (ROPE, 10 scenes, historical protocol, 872 objects)

| Configuration | AUC25 | AUC50 | AUC75 | VUS 10°5cm | Rotation (°) | Translation (cm) |
|---|---|---|---|---|---|---|
| FP32, RADIO PyTorch | 47.83 | 29.57 | 5.36 | 29.16 | 26.4 | 1.03 |
| FP32, RADIO TensorRT FP16 | 36.18 | **18.37** | 2.27 | 18.98 | **48.5** | 1.41 |
| FP16, RADIO TensorRT FP16 | 36.27 | 18.43 | 2.30 | 19.04 | 48.3 | 1.41 |

**The TensorRT FP16 RADIO engine degrades accuracy heavily** (AUC50 −11 points, rotation error ×1.8). The FP16 autocast of the rest of the network changes nothing on top of it, so the engine's features are the cause. The speed numbers are not reportable as an optimization until the engine reproduces PyTorch's accuracy. First hypothesis, FP16 overflow inside the ViT-L, was **refuted** by the second session below: the FP32 engine is just as wrong, so the ONNX export is the cause.

The baseline (152.9 ms) is faster than on 2026-11-27 (165.1 ms): a different T4. Compare only within this folder.

## Second session (15:08): RADIO check (`radio_check_1508.json`)

`pose-radio-check` on 16 objects, features compared with PyTorch FP32 (time per object, batch 1):

| Variant | ms | Worst cosine (layer 8 / 16 / 23) | Verdict |
|---|---|---|---|
| PyTorch FP32 (reference) | 88.7 | — | — |
| **PyTorch FP16 autocast** | **27.4** | 1.000 / 1.000 / 1.000 | **ok** |
| TensorRT mixed | 17.6 | 0.75 / 0.48 / 0.45 | wrong |
| TensorRT fp16 | 17.3 | 0.75 / 0.48 / 0.45 | wrong |
| TensorRT fp32 | 86.1 | 0.75 / 0.48 / 0.45 | wrong |

All three TensorRT engines are wrong **in the same way**, FP32 included, and the reference features are small (max |value| 2 / 4 / 7): this is not FP16 overflow but a difference in the ONNX graph itself. The export is now tried in several variants (attention as explicit matmuls or fused, with or without constant folding), each checked with ONNX Runtime before TensorRT builds from it (`bench/pose_trt.py`, `select_onnx`). Meanwhile, **PyTorch FP16 autocast** of RADIO alone is correct and 3.2× faster: `--radio-backend pytorch-fp16`.
