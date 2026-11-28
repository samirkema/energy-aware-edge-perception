# Evaluation report

## 6D pose (F2G-Pose): accuracy

AUC = area under the 3D IoU curve (%); VUS = pose accuracy surface at 5°/10° × 2/5 cm (%). Rows not marked full test use a subset or the bundled single-object sample.

| Configuration | Split | Full test | Objects | AUC25 | AUC50 | AUC75 | VUS 5°2cm | VUS 10°5cm | Rotation (°) | Translation (cm) |
|---|---|---|---|---|---|---|---|---|---|---|
| f2g-pose-pytorch-bf16 | rope | no | 872 | 47.61 | 29.46 | 5.39 | 11.52 | 29.25 | 26.45 | 1.029 |

## 6D pose (F2G-Pose): latency, throughput, energy (mean ± std over runs)

Latency = RGB-D in, pose out (pre-processing + upload + network + decoding); model = network only.

| Configuration | Split | Mode | Runs | Latency (ms) | p95 (ms) | Pre (ms) | Model (ms) | FPS | Energy/frame (mJ) |
|---|---|---|---|---|---|---|---|---|---|
| f2g-pose-pytorch-fp32 | rope | pose+shape | 10 | 176.07 ± 0.81 | 207.88 ± 2.31 | 32.92 ± 0.36 | 141.29 ± 0.56 | 5.7 ± 0.0 | 11318.3 |
| f2g-pose-pytorch-fp32-poseonly | rope | pose-only | 10 | 176.15 ± 1.99 | 209.03 ± 3.24 | 33.83 ± 1.14 | 140.40 ± 0.78 | 5.7 ± 0.1 | 11297.7 |
| f2g-pose-pytorch-fp32-gpuprep | rope | pose+shape | 1 | 169.23 | 198.24 | 21.90 | 145.32 | 5.9 | 10971.9 |

### F2G-Pose: time per network stage (ms, mean over runs; CUDA events)

| Configuration | Mode | Pre-processing | RADIO | Fusion | DGCNN | MoE transformer | Heads + rest | Network |
|---|---|---|---|---|---|---|---|---|
| f2g-pose-pytorch-fp32 | pose+shape | 32.92 | 96.52 | 2.60 | 7.27 | 28.59 | 6.31 | 141.29 |
| f2g-pose-pytorch-fp32-poseonly | pose-only | 33.83 | 96.42 | 2.60 | 7.24 | 29.05 | 5.10 | 140.40 |
| f2g-pose-pytorch-fp32-gpuprep | pose+shape | 21.90 | 99.16 | 2.58 | 7.21 | 29.61 | 6.75 | 145.32 |


_Wilcoxon: requires at least 6 paired runs. Energy "—": no counter available (e.g. macOS)._