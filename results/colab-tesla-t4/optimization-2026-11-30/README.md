# F2G-Pose optimization: validated result — Colab Tesla T4, 2026-11-30

Results of `notebooks/colab_f2g_optimization.ipynb` at commit `7525063`, copied from Drive (`edge-perception/results-f2g-tesla-t4/optimization-2026-11-30_…`). One session, one GPU. The run stopped (Colab GPU quota) after the speed runs; only the final report cell did not run, and these tables are computed from the CSVs.

| Name | Configuration |
|---|---|
| `baseline` | FP32, CPU pre-processing, RADIO in PyTorch FP32 (F2G-Pose as published, speed setting) |
| `optimized` | FP32, outlier filter on the GPU, **RADIO as a TensorRT FP16 engine** built from a validated ONNX export |

## 1. RADIO check (`radio_check.json`, 16 objects, batch 1)

| Variant | ms per object | Worst feature cosine vs PyTorch FP32 (layers 8 / 16 / 23) | Verdict |
|---|---|---|---|
| PyTorch FP32 (reference) | 85.4 | — | — |
| PyTorch FP16 autocast | 26.5 | 1.0000 / 1.0000 / 1.0000 | ok |
| ONNX export `eager-attn`, ONNX Runtime (CPU) | — | 1.0000 / 1.0000 / 1.0000 | ok |
| TensorRT fp32 | 91.7 | 1.0000 / 1.0000 / 1.0000 | ok |
| TensorRT mixed | 19.5 | 0.9997 / 0.9997 / 0.9999 | ok |
| **TensorRT fp16** | **16.6** | 0.9996 / 0.9998 / 0.9999 | **ok, fastest: used** |

**Root cause of the earlier failures.** With RADIO's attention exported as explicit matmuls + softmax (`eager-attn`), even the all-FP16 engine is correct. The engines of 2026-11-29 were built from an export using PyTorch's fused `scaled_dot_product_attention`, and were wrong in every precision, FP32 included (cosine 0.75 / 0.48 / 0.45). FP16 was never the problem: the fused-attention export was. The fix is to validate the ONNX graph with ONNX Runtime before compiling it.

## 2. Accuracy (ROPE, 10 scenes, historical protocol, 872 objects, 39 categories)

| Configuration | AUC25 | AUC50 | AUC75 | Rotation (°) | Translation (cm) |
|---|---|---|---|---|---|
| FP32, RADIO PyTorch | 47.83 | 29.57 | 5.36 | 26.43 | 1.027 |
| FP32, RADIO TensorRT fp16 | 47.86 | **29.54** | 5.33 | 26.39 | 1.027 |

**Accuracy is preserved** (AUC50 −0.03 points, rotation and translation errors unchanged).

## 3. Speed and energy (6 runs per configuration, interleaved: 3 rounds × 2 runs, 500 objects per run after 30 warm-up, 30 s cooldown; Welch t-test)

| | Baseline | Optimized | Change | p |
|---|---|---|---|---|
| **End-to-end latency (ms per object)** | 160.1 ± 4.9 | **66.8 ± 0.5** | **×2.40 (−58 %)** | 6e-8 |
| p95 latency (ms) | 194.0 | 95.7 | ×2.03 | 3e-8 |
| **Throughput (objects/s)** | 6.2 | **14.9** | **+139 %** | 2e-13 |
| **GPU energy per object (J)** | 10.22 | **3.99** | **−61 %** | 5e-8 |
| Mean GPU power (W) | 63.6 | 59.7 | −6 % | 2e-6 |
| Peak GPU memory (MB) | 1650 | 427 | −74 % | — |

Time per stage (ms per object; CUDA events for the network, wall clock for CPU stages):

| Stage | Baseline | Optimized | Speed-up |
|---|---|---|---|
| CPU pre-processing | 31.6 | 18.3 | ×1.73 (outlier filter on the GPU) |
| Upload | 1.2 | 1.1 | — |
| **RADIO** | **84.5** | **11.4** | **×7.39** |
| Fusion | 2.2 | 1.4 | ×1.63 |
| DGCNN | 6.2 | 3.6 | ×1.71 |
| MoE transformer | 27.3 | 24.5 | ×1.12 |
| Heads + shape | 6.3 | 5.9 | ×1.07 |
| Decoding | 0.6 | 0.5 | — |
| Network (sum) | 126.5 | 46.8 | ×2.71 |

**Amdahl.** RADIO is 52.8 % of the baseline time; its ×7.39 speed-up alone predicts ×1.84 end to end. The measured ×2.40 also includes the GPU pre-processing (−13 ms) and smaller gains in the other stages.

**Unexplained but consistent:** fusion and DGCNN, which are unchanged code, are 1.6–1.7× faster in the optimized configuration. A likely cause, not verified: the baseline runs close to the T4's 70 W power limit (63.6 W mean, FP32 RADIO), which lowers the GPU clock for every stage. Another possibility: less memory traffic once the PyTorch RADIO weights (1.2 GB) leave the GPU. Not to be claimed without a clock measurement.

**Variance:** within each round the second baseline run is slower (≈ 154–157 → 163–165 ms), consistent with heating. The optimized runs are stable (± 0.5 ms).

## 4. What remains

After this optimization the MoE transformer is the largest stage (24.5 ms, 37 %), then the CPU pre-processing (18.3 ms, 27 %). Both were then optimized on the RTX 5060: see [`pose_acceleration/`](../../../pose_acceleration/README.md).
