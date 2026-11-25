# Evaluation workflow

This workflow measures the **6 criteria from the proposal** (section 6) for any configuration (model × backend × precision × resolution):
latency, throughput (FPS), speed-up, energy per frame, energy reduction, accuracy (mAP).

```
evaluation/
  run.py              CLI: info | accuracy | perf | stream | report
  bench/datasets.py   COCO val2017, VisDrone2019-VID, MOT17 (+ annotation conversion to COCO format)
  bench/detectors.py  Detector interface + Ultralytics implementation (YOLO26, YOLO11...)
  bench/timing.py     per-frame timer: CUDA events (NVIDIA GPU), otherwise wall clock + synchronization
  bench/energy.py     GPU (NVML) and CPU (RAPL, Linux) energy
  bench/accuracy.py   mAP with pycocotools
  bench/perf.py       repeated latency / FPS / energy runs, one frame at a time
  bench/streaming.py  StreamingDetector interface (submit / get) for pipelines that overlap frames
  bench/pipelines.py  reference 3-stage threaded pipeline (pre / GPU / post)
  bench/stream.py     "camera" benchmark: end-to-end latency, throughput, dropped frames
  bench/report.py     statistics, paired tests, plots, report.md
results/              (created automatically) CSV, prediction JSON, figures, report.md
```

## Installation

```bash
pip3 install -r evaluation/requirements.txt
```

On the NVIDIA laptop (Ubuntu), to make RAPL (CPU energy) readable without root:

```bash
sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj
```

Check what is detected (GPU, energy counters, datasets):

```bash
python3 evaluation/run.py info
```

## 1. Accuracy: `accuracy`

```bash
python3 evaluation/run.py accuracy --weights models/weights/yolo26n.pt --dataset coco
```

- `--dataset coco`: mAP on the 5,000 val2017 images, over the 80 classes. **This is the reference.**
- `--dataset visdrone`: VisDrone classes mapped to COCO (person, bicycle, car, motorcycle, bus, truck). Tricycles and "ignored" regions count neither as correct nor as false detections.
- `--dataset mot17`: `person` class only, on the 7 `train` sequences (the only annotated ones).
- `--limit N`: quick subset for testing (N images, or N frames per sequence).
- The confidence threshold defaults to **0.001**, as the mAP protocol requires. Do not change it for an accuracy measurement.

Results are appended to `results/accuracy_summary.csv`, and raw predictions are stored in `results/accuracy/<tag>__<dataset>.json`.

## 2. Latency, throughput, energy: `perf`

```bash
python3 evaluation/run.py perf --weights models/weights/yolo26n.pt --dataset visdrone --runs 10 --frames 1000 --warmup 100
```

For each run:
1. `--warmup` frames (100 by default) are processed and **discarded**;
2. `--frames` frames are timed one by one, while the energy counters cover exactly this window;
3. one row is written to `results/perf_summary.csv` and the per-frame details to `results/perf/<tag>/<dataset>/run_XX.csv`.

Important points:
- **Images are loaded into RAM before the measurement** (`--preload`, 300 images by default, reused in a loop). So we measure the model (pre-processing + inference + post-processing), not disk reads. The capture stage is part of the parallel pipeline and is measured separately.
- `--seq` picks the sequence, or runs several back to back. MOT17 example: `--seq MOT17-04-FRCNN MOT17-05-FRCNN MOT17-13-FRCNN` (static camera, hand-held camera, camera in a bus).
- `--power-mode` is just a label stored in the results (`AC`, `battery`, `cap-60W`...). The setting itself is applied before launching, for example `sudo nvidia-smi -pl 60`.
- `--cooldown 30` adds a pause between two runs, to limit the effect of heating.
- Main columns: `latency_mean_ms`, `latency_p95_ms`, `cuda_event_mean_ms`, `pre/infer/post_mean_ms`, `fps`, `energy_gpu_J_per_frame`, `energy_cpu_J_per_frame`, `energy_total_J_per_frame`, `gpu_power_avg_W` and the GPU temperature at the start and end.

## 3. Pipelines and video streams: `stream`

`perf` processes frames one at a time: a pipeline that overlaps several frames (multi-stream CUDA, threaded stages) cannot show its gain there. `stream` simulates a camera:

```bash
python3 evaluation/run.py stream --weights models/weights/yolo26n.pt --dataset visdrone \
    --pipeline threaded --fps 30 60 0 --runs 10 --frames 1000
```

- `--fps 30`: frame *k* arrives at t0 + k/30. Since a real camera only keeps its latest frame, a frame is **dropped** if a newer one has already arrived when the pipeline can take it, or if `--max-inflight` frames (4 by default) are already in the pipeline.
- `--fps 0`: saturation, frames are sent as soon as the pipeline accepts them. Gives the maximum throughput and the latency under full load.
- **End-to-end latency** = detections output − frame arrival, waiting time included. We also measure the actual processed **throughput**, the **drop rate** and the energy per processed frame.
- `--pipeline`:
  - `sequential`: any detector (`--detector` included), without overlap. This is the reference;
  - `threaded`: reference 3-stage pipeline, each stage in its own thread, connected by bounded queues (`--depth`). CPU pre-processing | upload + network + NMS on GPU (dedicated CUDA stream) | result copy. Same detections as `sequential`, only the scheduling changes;
  - `module:Class`: the team's pipeline (see below).
- Results: `results/stream_summary.csv` (one row per run) and `results/stream/<tag>/<pipeline>-<arrival>/<dataset>/run_XX.csv` (per frame: latency, dropped or not, mode, time per stage).

The report compares each pipeline with the `sequential` mode for the same model and the same arrival rate (throughput gain, latency ratio, paired t-test) and plots the **throughput vs p95 latency** trade-off.

## 4. Report: `report`

```bash
python3 evaluation/run.py report --baseline yolo26n-pytorch-fp32-640
```

The report `results/report.md` contains:
- accuracy per configuration;
- latency, p95, FPS and energy (**mean ± standard deviation** over runs);
- for each configuration: **speed-up**, **energy reduction** and **paired t-test + Wilcoxon** (Wilcoxon from 6 runs on) against the baseline;
- figures in `results/figures/`: bars with 95 % CI, latency boxplot, speed-up, **mAP vs energy Pareto** (or vs latency if energy cannot be measured).

## Plugging in a pipeline that overlaps frames (multi-stream, adaptive controller)

```python
# my_pipeline.py
from bench.detectors import Detections

class StreamYolo:
    def __init__(self, weights, imgsz=640, device="cuda:0", conf=0.25, **kw):
        self.name, self.device = "yolo26n-trt-3streams", device
    def submit(self, frame_id, img_bgr):        # returns quickly; may block if the pipeline is full
        ...
    def get(self, timeout):                     # next finished frame (any order) or None
        return frame_id, Detections(xyxy=..., conf=..., cls=..., meta={"mode": "int8-480"})
    def close(self): ...
    def info(self):
        return {"model": self.name, "backend": "tensorrt", "pipeline": "trt-3streams"}
```

```bash
PYTHONPATH=. python3 evaluation/run.py stream --pipeline my_pipeline:StreamYolo --weights yolo26n.engine --precision int8 --fps 30 0
```

An **adaptive controller** reports the configuration chosen for each frame in `meta["mode"]`: it is logged per frame, and the share of each mode appears in the `modes` column of the summary. `bench/pipelines.py` is a good starting template.

## Naming configurations (`--tag`)

By default, the tag is `<model>-<backend>-<precision>-<imgsz>`, for example `yolo26n-tensorrt-int8-640`. **The same tag must be used for `accuracy` and `perf`**, otherwise the Pareto plot cannot link the two measurements.

The backend is inferred from the weights extension: `.pt` (PyTorch), `.onnx` (ONNX Runtime), `.engine` (TensorRT), `.mlpackage` (CoreML). The precision is given with `--half` or `--precision int8`, because a TensorRT engine does not itself say whether it is INT8.

### YOLO26: with or without NMS (`--nms-free`)

By default, Ultralytics runs YOLO26 with its "one-to-many" head **followed by NMS**, exactly like YOLO11. The **NMS-free** mode ("one-to-one" head) is only enabled with `--nms-free`, and the tag then gets the `-e2e` suffix. To measure the cost of NMS, evaluate both variants. On COCO val2017, both give the same mAP: 0.402 with NMS, 0.401 without.

## Plugging in the optimization team's pipeline

Any pipeline can be evaluated as is if it exposes this interface:

```python
# my_pipeline.py
from bench.detectors import Detections

class FastYolo:
    def __init__(self, weights, imgsz=640, device="cuda:0", conf=0.25, **kw):
        self.name, self.device, self.conf = "yolo26n-fused", device, conf
        ...
    def predict(self, img_bgr):                     # np.ndarray HxWx3 BGR
        ...
        return Detections(xyxy=..., conf=..., cls=...)   # cls = COCO-80 index (0 = person)
    def info(self):
        return {"model": self.name, "backend": "tensorrt+cuda-preproc"}
```

```bash
PYTHONPATH=. python3 evaluation/run.py perf --detector my_pipeline:FastYolo --weights yolo26n.engine --precision int8 --dataset visdrone
```

## Typical experiment plan

```bash
# FP32 baselines (PyTorch), to run on the NVIDIA laptop
for m in yolo26n yolo11n; do
  python3 evaluation/run.py accuracy --weights models/weights/$m.pt --dataset coco
  python3 evaluation/run.py perf     --weights models/weights/$m.pt --dataset visdrone --runs 10
  python3 evaluation/run.py perf     --weights models/weights/$m.pt --dataset mot17 --seq MOT17-04-FRCNN MOT17-13-FRCNN --runs 10
  python3 evaluation/run.py stream   --weights models/weights/$m.pt --dataset visdrone --pipeline sequential --fps 30 0 --runs 10
  python3 evaluation/run.py stream   --weights models/weights/$m.pt --dataset visdrone --pipeline threaded   --fps 30 0 --runs 10
done
# Then each optimized version (.engine FP16/INT8...) with the same commands, and:
python3 evaluation/run.py report --baseline yolo26n-pytorch-fp32-640
```

## Known limitations

- **Mac (Apple Silicon)**: no energy counter, so energy shows up as NaN. There are no CUDA events either: latency is measured with the wall clock and `torch.mps.synchronize()`. The Mac is used to develop and test the workflow. **The numbers in the final report must come from the NVIDIA laptop.**
- NVML energy covers **the whole card** during the measurement window, idle consumption included. To compare configurations, keep the same conditions: same power mode, cooled-down GPU, no other heavy program running in parallel.
- The VisDrone and MOT17 mAPs are for **comparing configurations with each other**. Because of the class mapping, they are not comparable to the official leaderboards of these benchmarks.
- The `threaded` pipeline has only been tested on the Mac (MPS). Its CUDA code (pinned memory, dedicated stream, completion event) still needs to be validated on the NVIDIA laptop.
- For INT8 calibration, use images from **COCO train2017** and never val2017, otherwise the mAP is biased.
