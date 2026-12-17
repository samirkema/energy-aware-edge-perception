# Toward Real-Time Drone Perception: Following the Bottleneck in a Foundation-Model 6D Pose Estimator

Code and recorded results of the paper (NTU Parallel Programming mini-conference, Fall 2026, paper #47).

**Authors:** Samir Tamboura, Harshil Jain, Ching-En Kung. National Taiwan University.

We speed up **F2G-Pose**, a foundation-model 6D object pose estimator, on one laptop GPU (RTX 5060) by following its bottleneck: compile the RADIO ViT-L backbone with TensorRT, remove the synchronizations of the mixture-of-experts (MoE), batch the objects of a frame, prefetch on the CPU, then lower the backbone's precision under an accuracy rule fixed in advance.

## Main results

On a labeled ROPE subset (37 frames, 186 objects), RTX 5060 Laptop GPU:

| Configuration | Objects/s | Speedup | Accuracy (AUC50) |
|---|---|---|---|
| Original F2G-Pose, FP32 | 8.8 | 1× | 28.69 % |
| Original F2G-Pose, BF16 | 15.7 | 1.78× | 28.71 % |
| All optimizations, mixed FP16/FP32 backbone | **64.2** | **7.3×** vs FP32, **4.1×** vs BF16 | 28.72 % |

The BF16 comparison comes from its own session, where both were timed together (63.9 vs 15.7 objects/s, median same-round ratio 4.11×): [`sparse-ablation-20261209-212013-299400434`](pose_acceleration/results/sparse-ablation-20261209-212013-299400434/summary.txt).

**Limits.** The pose stage sustains a 10 Hz camera, but its median latency is 164 ms (125 ms with parallel preparation), above the 100 ms budget. Everything was measured on a laptop GPU, not on a drone or an embedded board.

## Where to find each result

| Paper | Content | Where |
|---|---|---|
| Tables 3–6 and 8, Figures 2–4, Appendices D–E | F2G-Pose: speedup, ablation, accuracy, precision, streaming | [`pose_acceleration/`](pose_acceleration/README.md): **start here**. Its README gives the command and the archived result for each table |
| Table 7, Appendix B | YOLO11n detector on the RTX 5060: speed, accuracy, GPU energy | Results: [`results/yolo-rtx5060/`](results/yolo-rtx5060/README.md). Code: [`detector_tensorrt/`](detector_tensorrt/README.md) |
| Table 9, Figure 5 | Drone budget | Computed from the two rows above |
| Appendix F | First prototypes on a cloud T4 | [`results/colab-tesla-t4/`](results/colab-tesla-t4/README.md), [`notebooks/`](notebooks/) |

**Notes.** [`detector_tensorrt/`](detector_tensorrt/README.md) is the portable version of the detector workflow (TensorRT engine export, accuracy, timing, energy checks). The paper's laptop numbers came from an earlier version of it.

## Hardware and environment

| | Paper results | Cloud prototypes (Appendix F) |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop, 8 GB | NVIDIA T4 (Google Colab) |
| OS | Ubuntu 22.04 on WSL2, Windows host | Linux |
| Software for F2G-Pose | Python 3.10, PyTorch 2.7.1 (CUDA 12.8), TensorRT 10.9 | PyTorch 2.4.0, TensorRT 10.3 |

Full versions, setup steps and environment variables: [`pose_acceleration/README.md`](pose_acceleration/README.md#hardware-and-environment).

## Repository layout

```text
.
├── pose_acceleration/   the paper's main work: F2G-Pose optimizations, run scripts, recorded results
├── detector_tensorrt/   YOLO11n in PyTorch and TensorRT, FP32 / FP16 / INT8: build, run and compare
├── evaluation/          measurement harness: detector and pose accuracy, latency, throughput, energy
├── pose_inputs/         builds the ROPE evaluation subset and checks the inputs (CPU only)
├── notebooks/           Colab and Kaggle notebooks for the T4 prototypes
├── results/
│   ├── yolo-rtx5060/    detector results of the paper
│   ├── colab-tesla-t4/  F2G-Pose prototypes on the T4
│   └── ...              early detector runs on a MacBook (not in the paper)
├── tools/               statistics over runs
├── scheduling/          scheduling baselines (FIFO, EDF, fixed batching) and trace replay (not in the paper)
├── scripts/             dataset download, F2G-Pose installation, video rebuild
├── models/weights/      YOLO11n and YOLO26n COCO weights
└── docs/                datasets, prior art, original proposal, detector development notes
```

## Quick start

**Check the code without a GPU**

```bash
pip3 install -r pose_inputs/requirements.txt pandas matplotlib scipy
python3 -m pytest pose_inputs/tests tools/tests scheduling/tests -q
```

13 of the 46 tests use the example data of F2G-Pose and are skipped without it. To run them too: `git clone https://github.com/jrryzh/F2G-Pose models/F2G-Pose`.

**Reproduce the pose results** (Linux, NVIDIA RTX GPU): follow [`pose_acceleration/README.md`](pose_acceleration/README.md#setup). `scripts/install_f2g.sh` installs F2G-Pose and its weights.

**Run the detector harness**

```bash
pip3 install -r evaluation/requirements.txt
bash scripts/download_data.sh            # about 5 GB
python3 evaluation/run.py info           # hardware, energy counters, datasets
python3 evaluation/run.py accuracy --weights models/weights/yolo11n.pt --dataset coco
python3 evaluation/run.py perf     --weights models/weights/yolo11n.pt --dataset visdrone
```

More commands: [`evaluation/README.md`](evaluation/README.md), [`tools/README.md`](tools/README.md), [`scheduling/README.md`](scheduling/README.md).

## Third-party code and data

F2G-Pose, RADIO, Ultralytics YOLO, TensorRT, COCO, VisDrone and ROPE / Omni6DPose belong to their authors and keep their own licenses.
