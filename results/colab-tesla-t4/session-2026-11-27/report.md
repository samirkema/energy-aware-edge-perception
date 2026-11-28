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
| f2g-pose-pytorch-fp32 | rope | pose+shape | 10 | 165.05 ± 3.47 | 198.70 ± 3.73 | 32.37 ± 0.43 | 130.72 ± 3.13 | 6.1 ± 0.1 | 10747.6 |
| f2g-pose-pytorch-fp32-poseonly | rope | pose-only | 10 | 165.31 ± 1.35 | 197.03 ± 1.89 | 31.88 ± 0.83 | 131.60 ± 0.55 | 6.0 ± 0.0 | 10812.3 |
| f2g-pose-pytorch-fp32-gpuprep | rope | pose+shape | 10 | 154.58 ± 0.65 | 180.54 ± 1.02 | 19.79 ± 0.22 | 132.97 ± 0.42 | 6.5 ± 0.0 | 10271.4 |
| f2g-pose-pytorch-fp32-poseonly-gpuprep | rope | pose-only | 6 | 153.75 ± 0.29 | 179.48 ± 0.81 | 20.08 ± 0.11 | 131.87 ± 0.20 | 6.5 ± 0.0 | 10212.5 |

### F2G-Pose: time per network stage (ms, mean over runs; CUDA events)

| Configuration | Mode | Pre-processing | RADIO | Fusion | DGCNN | MoE transformer | Heads + rest | Network |
|---|---|---|---|---|---|---|---|---|
| f2g-pose-pytorch-fp32 | pose+shape | 32.37 | 88.16 | 2.27 | 6.32 | 27.64 | 6.32 | 130.72 |
| f2g-pose-pytorch-fp32-poseonly | pose-only | 31.88 | 90.39 | 2.32 | 6.45 | 27.53 | 4.90 | 131.60 |
| f2g-pose-pytorch-fp32-gpuprep | pose+shape | 19.79 | 91.21 | 2.28 | 6.33 | 27.01 | 6.15 | 132.97 |
| f2g-pose-pytorch-fp32-poseonly-gpuprep | pose-only | 20.08 | 91.16 | 2.27 | 6.32 | 27.22 | 4.88 | 131.87 |


_Wilcoxon: requires at least 6 paired runs. Energy "—": no counter available (e.g. macOS)._