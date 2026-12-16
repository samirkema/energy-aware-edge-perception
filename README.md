# Energy-Aware Parallel Inference for Real-Time Edge Perception

Parallel Programming project (NTU CSIE). The goal is to optimize lightweight detectors (YOLO26n, YOLO11n...) with TensorRT FP16/INT8, a multi-stream CUDA pipeline and an adaptive controller, then measure the **accuracy / latency / energy** trade-off.
The full proposal is in [docs/Research_Project_Proposal.docx](docs/Research_Project_Proposal.docx). The dataset choices are in [docs/DATASETS.md](docs/DATASETS.md).

## Repository layout

```text
.
├── README.md                  this file
├── docs/                      proposal, dataset choices (DATASETS.md), prior art (PRIOR_ART.md),
│                              F2G-Pose MoE optimization task (MOE_TASK.md),
│                              next F2G-Pose optimizations: per-frame batching, CPU/GPU pipeline (NEXT_OPTIMIZATIONS.md)
├── evaluation/                measurement harness: mAP, latency, FPS, energy, report
│   ├── run.py                 single entry point (info, accuracy, perf, stream, pose-*, report)
│   └── bench/                 datasets, detectors, pipelines, timing, energy, F2G-Pose runner
├── pose_acceleration/         code, run scripts and recorded results of the paper's 6D pose experiments (RTX 5060)
├── pose_inputs/               CPU-only F2G-Pose input preparation (ROPE subsets, AgiBot RGB-D stream)
│   ├── rope_tools.py          ROPE -> F2G inputs, eval subsets, checks against an F2G run
│   ├── fetch_rope_scenes.py   download chosen ROPE scenes
│   ├── agibot_tools.py        AgiBot audit, depth registration, F2G sample, frame stream
│   ├── mp4_samples.py         raw MP4 sample reader (16-bit depth OpenCV cannot decode)
│   ├── artifacts/{rope,agibot}/  generated manifests, samples, audit
│   ├── reference/             files copied from the Colab F2G run, used for comparisons
│   └── tests/
├── tools/                     result analysis: validation, deduplication, statistics over runs
│   └── analyze_runs.py
├── scheduling/                baseline schedulers (FIFO, EDF, fixed batching) + trace replay
├── scripts/                   data download, video rebuild, F2G-Pose install
├── notebooks/                 F2G-Pose notebooks: Colab (full study; optimization test) and Kaggle (optimization test)
├── models/weights/            YOLO26n / YOLO11n COCO weights
│                              (models/F2G-Pose and models/ultralytics are local clones, ignored by Git)
├── results/                   CSV, report.md, figures (written by evaluation/run.py)
│   ├── colab-tesla-t4/        F2G-Pose results from Colab
│   ├── analysis/              summary.csv, figures (tools/analyze_runs.py)
│   └── scheduling/            replay curves (scheduling/replay.py)
└── data/                      datasets, ignored by Git (see scripts/download_data.sh)
```

| Part | Where to start |
|---|---|
| Detection (YOLO, TensorRT, pipelines, energy) | [evaluation/README.md](evaluation/README.md) |
| 6D pose: running and measuring F2G-Pose | [evaluation/README.md](evaluation/README.md) (`pose-accuracy`, `pose-perf`), [notebooks/colab_f2g_pose.ipynb](notebooks/colab_f2g_pose.ipynb), [notebooks/colab_f2g_optimization.ipynb](notebooks/colab_f2g_optimization.ipynb), [notebooks/kaggle_f2g_optimization.ipynb](notebooks/kaggle_f2g_optimization.ipynb), [scripts/install_f2g.sh](scripts/install_f2g.sh) |
| **6D pose acceleration: code and results of the paper** (TensorRT, batched MoE, object batching, prefetch, precision) | [pose_acceleration/README.md](pose_acceleration/README.md) |
| 6D pose: preparing and checking inputs (CPU) | [pose_inputs/README.md](pose_inputs/README.md) |
| Analysis of runs (statistics, deduplication) | [tools/README.md](tools/README.md) |
| Scheduling baselines and replay | [scheduling/README.md](scheduling/README.md), [docs/PRIOR_ART.md](docs/PRIOR_ART.md) |
| Results | [results/report.md](results/report.md), [results/colab-tesla-t4/](results/colab-tesla-t4/README.md), [results/analysis/](results/analysis/summary.csv), [results/scheduling/](results/scheduling/) |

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

F2G-Pose inputs (CPU only, no GPU needed):

```bash
pip3 install -r pose_inputs/requirements.txt
python3 -m pytest pose_inputs/tests -q    # 21 tests on bundled and synthetic data
```

Analysis and scheduling (CPU only):

```bash
python3 -m pytest tools/tests scheduling/tests -q
python3 tools/analyze_runs.py results/perf_summary.csv results/colab-tesla-t4/*/pose_perf_summary.csv \
  --per-frame-root results --out results/analysis
python3 -m scheduling.replay --trace-dir results/perf/yolo26n-pytorch-fp32-640/visdrone \
  --rates 20 40 60 80 --slo-ms 50 --out results/scheduling/measured_yolo26n_mac
```

## Videos for live tests

VisDrone2019-VID and MOT17 are videos, but are distributed as one JPEG per frame. `scripts/make_videos.py` rebuilds one `.mp4` per sequence (H.264, native resolution and frame rate) in `data/videos/visdrone/` and `data/videos/mot17/`:

```bash
python3 scripts/make_videos.py                     # after scripts/download_data.sh; --max-width 1920 to shrink the 4K drone videos
yolo predict model=models/weights/yolo26n.pt source=data/videos/visdrone/uav0000086_00000_v.mp4 show=True
```

`show=True` opens a window with the boxes and labels drawn live; `save=True` writes the annotated video to `runs/detect/`. Frame rates come from MOT17's `seqinfo.ini` (14, 25 or 30 fps); VisDrone-VID publishes none, so 30 fps is used. These videos are for watching; the measurements (`perf`, `stream`) keep reading the frames directly.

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
