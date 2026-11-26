# Energy-Aware Parallel Inference for Real-Time Edge Perception

Parallel Programming project (NTU CSIE). The goal is to optimize lightweight detectors (YOLO26n, YOLO11n...) with TensorRT FP16/INT8, a multi-stream CUDA pipeline and an adaptive controller, then measure the **accuracy / latency / energy** trade-off.
The full proposal is in `Research_Project_Proposal.docx`.

## Contents

| Folder | Contents |
|---|---|
| `evaluation/` | Evaluation workflow: mAP, latency, FPS, energy, statistics, plots. See [evaluation/README.md](evaluation/README.md) |
| `models/weights/` | Official YOLO26n and YOLO11n weights pre-trained on COCO |
| `models/F2G-Pose/` | F2G-Pose clone (6D pose from RGB-D, separate repository, ignored by Git); evaluated with `pose-accuracy` / `pose-perf` |
| `scripts/download_data.sh` | Downloads COCO val2017, VisDrone2019-VID val and MOT17 into `data/` |
| `notebooks/colab_f2g_pose.ipynb` | Google Colab notebook for F2G-Pose: install, accuracy on ROPE, speed per stage, optimizations, report (YOLO is evaluated on the NVIDIA laptop) |
| `scripts/install_f2g.sh` | Installs F2G-Pose (official guide) on Linux + NVIDIA: environment, CUDA extensions, RADIO, weights, checks |
| `DATASETS.md` | Dataset choices and the role of each one |
| `results/` | Results (CSV, `report.md`, figures) |

## Quick start

```bash
pip3 install -r evaluation/requirements.txt
bash scripts/download_data.sh            # ≈ 5 GB
python3 evaluation/run.py info           # hardware, energy counters, datasets
python3 evaluation/run.py accuracy --weights models/weights/yolo26n.pt --dataset coco
python3 evaluation/run.py perf     --weights models/weights/yolo26n.pt --dataset visdrone
python3 evaluation/run.py stream   --weights models/weights/yolo26n.pt --dataset visdrone --pipeline threaded --fps 30 0
python3 evaluation/run.py report   --baseline yolo26n-pytorch-fp32-640
bash scripts/install_f2g.sh              # F2G-Pose, Linux + NVIDIA only (RTX laptop or Colab)
```

## First results: accuracy on COCO val2017 (5,000 images)

| Model | mAP@0.5:0.95 | mAP@0.5 |
|---|---|---|
| YOLO26n (with NMS) | 0.402 | 0.558 |
| YOLO26n (NMS-free, `--nms-free`) | 0.401 | 0.556 |
| YOLO11n | 0.387 | 0.541 |

## First speed measurements (MacBook Air M2, on battery, VisDrone, 6 runs) — indicative only

| Model | Frame by frame (`perf`) | Saturated stream, sequential | Saturated stream, 3-thread pipeline |
|---|---|---|---|
| YOLO26n | 15.7 ms, 64 FPS | 65 FPS, p95 22 ms | 85 FPS (×1.29), p95 61 ms |
| YOLO11n | 16.1 ms, 62 FPS | 75 FPS, p95 19 ms | 74 FPS (×0.99), p95 76 ms |

The pipeline only gains throughput at the cost of latency (frames wait in the queues), and only when the GPU is not already the bottleneck. At 30 fps, both modes keep up without dropping frames. Details in `results/report.md`.

The final numbers (latency, energy) must be measured on the NVIDIA laptop: the Mac has no CUDA, no TensorRT and no energy counter.
