# F2G-Pose on Google Colab (Tesla T4)

Results of `notebooks/colab_f2g_pose.ipynb`, copied from Google Drive (`edge-perception/results-f2g-tesla-t4/`).

| Folder | Content |
|---|---|
| `all-sessions/` | the raw CSVs, as written on Drive (both sessions together) |
| `session-2026-11-27/` | **main report**: 4 configurations, 6–10 runs each (`report.md`) |
| `session-2026-11-28/` | second session: 2 configurations complete, 1 run of `-gpuprep` (the GPU quota ran out) |

**Never average the two sessions.** Colab gave a different T4 each day: the same baseline took 165 ms on 2026-11-27 and 176 ms on 2026-11-28. Configurations are only compared within one session.

## Setup

ROPE, 10 scenes spread evenly over the 363 (`scenes.txt` on Drive). Accuracy: F2G-Pose's own evaluator, `historical` protocol (every 50th frame), BF16, 872 objects, 39 categories. Speed: `pose-perf`, FP32, 50 objects preloaded, 30 warm-up then 500 timed objects per run, CUDA events per network stage, NVML energy (GPU only; Colab has no RAPL).

## Main findings (session 2026-11-27)

**Accuracy reproduces the paper** on the subset: AUC50 29.5 (paper, full test: 28.2), AUC25 47.6 (46.7), AUC75 5.4 (6.2), rotation 26.4° (27.0°), translation 1.03 cm (1.18 cm). Identical in both sessions (deterministic).

**Where the time goes** (FP32 baseline, 165 ms end to end, 6.1 objects/s):

| Stage | ms | Share |
|---|---|---|
| RADIO v2.5-L backbone | 88.2 | 53 % |
| CPU pre-processing | 32.4 | 20 % |
| MoE transformer | 27.6 | 17 % |
| DGCNN | 6.3 | 4 % |
| Heads + shape decoder | 6.3 | 4 % |
| Fusion, upload, decoding | 4.1 | 2 % |

Network alone: 7.6 objects/s, vs 36.6 published on an RTX 4090 (×4.8, in line with the FP32 compute gap).

**Outlier filter on the GPU (`--prep gpu`)**, Welch t-test over runs:

| | Baseline | `-gpuprep` | Change | p |
|---|---|---|---|---|
| Pre-processing (pose+shape) | 32.4 ms | 19.8 ms | −39 % | 1e-19 |
| End-to-end latency (pose+shape) | 165.1 ms | 154.6 ms | −6.3 % | 4e-6 |
| End-to-end latency (pose only) | 165.3 ms | 153.8 ms | −7.0 % | 9e-11 |
| GPU energy per object (pose only) | 10.81 J | 10.21 J | −5.5 % | 8e-11 |

The network time does not change (131–133 ms), so the gain is entirely the pre-processing; the output is identical to the original (checked before timing).

**Pose only vs pose + shape**: no measurable difference (165.3 vs 165.1 ms, p = 0.83). Shape completion costs ≈ 1.4 ms of heads, lost in the noise.

## Caveats

- **Thermal drift**: the baseline ran first, on a cool GPU (61 → 76 °C), and slowed from 157 to 169 ms over its 10 runs; the `-gpuprep` runs came later, on a hot GPU. If anything this understates the GPU pre-processing gain. Use `--cooldown` in future runs.
- **BF16 speed not measured, and should not be on a T4**: Turing has FP16 and INT8 Tensor Cores but no BF16 acceleration. Measure `fp16` instead.
- Colab numbers are for the time split and relative gains, not absolute laptop or drone figures.

## Next optimization

RADIO is 53 % of the time: **RADIO in TensorRT FP16** comes first. By Amdahl's law, even a 5× faster RADIO would take the end-to-end latency from ≈ 155 ms to ≈ 85 ms. Then the MoE transformer (17 %) and the rest of the pre-processing (≈ 20 ms).
