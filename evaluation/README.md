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
  bench/pose.py       F2G-Pose (6D pose, RGB-D): accuracy with its own evaluator, latency / energy per stage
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
3. one row is written to `results/perf_summary.csv` and the per-frame details to `results/perf/<tag>/<dataset>/run_XX.csv`. The GPU power trace of the run is saved next to it, in `power_XX.csv` (`t_s`, `power_W`, `query_ms`).

Important points:
- **Images are loaded into RAM before the measurement** (`--preload`, 300 images by default, reused in a loop). So we measure the model (pre-processing + inference + post-processing), not disk reads. The capture stage is part of the parallel pipeline and is measured separately.
- `--seq` picks the sequence, or runs several back to back. MOT17 example: `--seq MOT17-04-FRCNN MOT17-05-FRCNN MOT17-13-FRCNN` (static camera, hand-held camera, camera in a bus).
- `--power-mode` is just a label stored in the results (`AC`, `battery`, `cap-60W`...). The setting itself is applied before launching, for example `sudo nvidia-smi -pl 60`.
- `--cooldown 30` adds a pause between two runs, to limit the effect of heating.
- Main columns: `latency_mean_ms`, `latency_p95_ms`, `cuda_event_mean_ms`, `pre/infer/post_mean_ms`, `fps`, `energy_gpu_J_per_frame`, `energy_cpu_J_per_frame`, `energy_total_J_per_frame`, `gpu_power_avg_W` and the GPU temperature at the start and end.

### How GPU energy is measured (since 2026-12-01)

- **GPU energy = integral of the NVML power samples** over the measurement window (trapezoidal rule, one sample every 20 ms; the instantaneous power is used when the driver exposes it, `gpu_power_source = instant`, else the averaged power, `average`). `gpu_power_avg_W` is this energy divided by the window.
- **The NVML cumulative energy counter is only a cross-check**, never the reported value: on the RTX 5060 laptop under WSL2 its deltas implied 78–6,177 W on a 92 W GPU (`results yolo/`, 2026-11-28), which made the first YOLO11n energy numbers unusable. It is stored in `gpu_energy_counter_J` and `gpu_energy_counter_ratio` (counter / integral).
- **`gpu_energy_check`** says whether a value can be used: `ok` (counter within 20 % of the integral), `no_counter`, `counter_disagrees` (integral kept, counter not trusted: say so in the paper), or `trace_invalid:<reason>`, in which case the energy is **NaN**. A trace is invalid with fewer than 10 samples, a gap over 1 s, a query slower than 100 ms, a query error, or a sample above 1.5 × the power limit.
- Use runs of **at least 10 s** (a warning is printed below): the averaged NVML power blurs about one second at each edge of the window. 1,000 frames of TensorRT YOLO11n last only about 3 s; use `--frames 10000` or more for it.
- Results measured before this change (`gpu_energy_source = nvml_counter`) used the counter and must not be mixed with the new ones (`nvml_power_integral`).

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

## 5. 6D pose (F2G-Pose): `pose-accuracy` and `pose-perf`

F2G-Pose is cloned in `models/F2G-Pose` (ignored by Git). It needs Linux, an NVIDIA GPU and its compiled CUDA extensions, so it does not run on the Mac (both commands stop with a clear message there).

### Installation (RTX laptop or Google Colab)

`scripts/install_f2g.sh` follows the official guide (`models/F2G-Pose/docs/INSTALL.md`) step by step:

1. Python 3.10 environment in `models/F2G-Pose/.venv` with the tested dependencies (PyTorch 2.4.0 + CUDA 12.4). If Python 3.10 is missing (Colab), it is fetched with `uv`;
2. builds the `pointnet2_ops` and `chamfer` CUDA extensions for the detected GPU, then installs `f2g-pose`;
3. RADIO v2.5-L: source at the pinned revision and weights (1.1 GB, SHA-256 checked);
4. F2G-Pose weights `f2g-pose.pt` (366 MB, SHA-256 checked);
5. checks: F2G-Pose's tests, then `pose-accuracy` and `pose-perf` on the bundled ROPE sample.

```bash
bash scripts/install_f2g.sh               # needs nvcc (CUDA 12 toolkit); clones F2G-Pose if missing
source models/F2G-Pose/f2g_env.sh         # in each new shell: venv, RADIO paths, TF32 off
```

Re-running skips the steps already done. The two extensions must be compiled with a **CUDA 12** `nvcc`: PyTorch 2.4.0 is a CUDA 12.4 build and refuses another major version. On the laptop, install the CUDA 12.4 toolkit first if `nvcc` 12.x is missing; `CUDA_HOME` and `TORCH_CUDA_ARCH_LIST` can be overridden. Colab now ships CUDA 13, so the notebook sets `F2G_INSTALL_CUDA12=1`: when no `nvcc` 12.x is found, the script installs the first complete CUDA 12.x compiler and headers from NVIDIA's apt repository (needs root). On Colab's Ubuntu 24.04 that is 12.6, since 12.4 is not published there; same major version as PyTorch's 12.4, so it is accepted. NVIDIA's `nvidia-cuda-nvcc-cu12` 12.4 PyPI wheel cannot replace it: it only ships `ptxas`. On Colab, run it in a cell with `!F2G_INSTALL_CUDA12=1 bash scripts/install_f2g.sh`, then call `!models/F2G-Pose/.venv/bin/python evaluation/run.py ...` (each `!` line is a new shell, so `source` does not carry over; the evaluator finds the RADIO and F2G-Pose weights at their install paths by default).

### Running

Without `--data-root`, both commands use the **bundled ROPE sample** (one teapot, `models/F2G-Pose/examples/rope`): enough to check the setup, not to report numbers. For real numbers, download Omni6DPose ROPE and pass `--data-root /path/to/Omni6DPose/ROPE` (metadata is read from the sibling `Meta/` folder).

```bash
# Accuracy: F2G-Pose's own evaluator and protocol (BF16, batch 32), comparable with the published numbers
python evaluation/run.py pose-accuracy --data-root $ROPE_ROOT

# Latency / FPS / energy: pose + shape, then pose only, 10 runs of 500 objects
python evaluation/run.py pose-perf --data-root $ROPE_ROOT --both-modes --runs 10
```

- `pose-accuracy` calls `f2g_pose.evaluate` unchanged, then appends one row to `results/pose_accuracy_summary.csv`: AUC25/50/75 (3D IoU), VUS 5°/10° × 2/5 cm, mean rotation and translation errors, number of objects, and whether it was the full test set. F2G-Pose's full output (manifests, raw predictions, `per_category.csv`, `metrics.json`) is kept in `results/pose/accuracy/<tag>__<split>-<protocol>-<time>/`. `--limit N` gives a quick subset; `--protocol historical` the earlier subset protocol (every 50th ROPE frame).
- `pose-perf` follows the `perf` protocol: `--warmup` objects discarded, then `--frames` objects timed one by one while the energy counters cover exactly that window. Each object is split into stages: `pre_ms` (CPU crop, back-projection, outlier removal), `upload_ms`, `model_ms` (CUDA events) and `post_ms` (decoding). **Latency = RGB-D in, pose out**, the sum of the stages. `model_fps` (network only) is the number to compare with the published 36.6 FPS on an RTX 4090. Objects are loaded into RAM first (`--preload`, 50 by default, cycled).
- **Network stages**: `pose-perf` also times the big blocks inside the network with CUDA events (no extra synchronisation): `radio_ms` (RADIO v2.5-L backbone), `fusion_ms` (fusion of its 3 feature maps), `dgcnn_ms` (DGCNN point tokens), `transformer_ms` (8-block Mixture-of-Experts transformer) and `heads_ms` (the rest: pose/size heads, shape decoder). `report` shows them in a separate table; `--no-stages` turns this off. On the Mac (MPS) these numbers are not meaningful, as MPS runs asynchronously.
- **GPU pre-processing (`--prep gpu`)**: on the ROPE sample, half of the pre-processing time (6.8 of 13.2 ms on the M2) is the k = 51 nearest-neighbour search of the outlier filter (scipy KDTree, CPU). `bench/pose_prep.py` is a copy of F2G-Pose's `prepare` where only this search runs on the GPU (distance matrix + top-k in float64), with the random draws unchanged, so the observation is identical and accuracy cannot change. With `--prep gpu`, `pose-perf` first checks this on the loaded samples (identical point selections out of 20 seeds per sample) and adds `-gpuprep` to the tag. On the Mac it was bit-identical on 50/50 seeds in float64; with MPS (float32 only) 3/50 seeds differ by one borderline point. The rest of the pre-processing (warpAffine, resizes, sampling, ≈ 6 ms) stays on the CPU.
- **Faster RADIO (`--radio-backend pytorch-fp16 | tensorrt`)**, for both commands. RADIO, F2G-Pose's frozen ViT-L backbone, is 53 % of the time per object on a T4. Two variants, both checked against PyTorch FP32 on 8 objects before every run (the run **stops** if the worst feature cosine is below 0.99; `--radio-min-cosine`, 0 disables):
  - `pytorch-fp16`: RADIO under FP16 autocast, the rest unchanged (tag `-radiofp16`). On a T4: 88.7 → 27.4 ms, cosine 1.000.
  - `tensorrt` (`--radio-trt-mode mixed|fp16|fp32`, tag `-radiotrt-<mode>`): `bench/pose_trt.py` exports the three feature maps F2G-Pose uses (layers 8, 16, 23) to ONNX (opset 17, dynamic batch), trying several export variants (attention as explicit matmuls or fused, with or without constant folding) and keeping the first whose **ONNX Runtime** output matches PyTorch (ONNX files in `models/F2G-Pose/weights/onnx/`, choice in `selected.json`); then builds a TensorRT engine (cached in `models/F2G-Pose/weights/trt/` per export variant, mode, GPU, TensorRT version and max batch), runs it on PyTorch's CUDA stream in place of `radio_encoder.forward_intermediates`, and moves the PyTorch RADIO weights off the GPU. `mixed` keeps normalisation, softmax, reductions, powers, square roots and divisions in FP32. History (`results/colab-tesla-t4/optimization-2026-11-29/`): the first export (fused attention, constant folding) gave wrong features in every mode, FP32 included (cosine 0.75 / 0.48 / 0.45), and the all-FP16 engine had dropped AUC50 from 29.6 to 18.4.
  - `pose-radio-check` prints, for PyTorch FP16 autocast, each ONNX export (ONNX Runtime) and each TensorRT mode: time, worst cosine, relative error per layer, verdict; it writes `pose/radio_check.json`.
  Needs TensorRT, ONNX and ONNX Runtime in the F2G-Pose environment: `F2G_TENSORRT=1 bash scripts/install_f2g.sh` (the Colab notebooks set it).
- Precision: `--precision fp32 | bf16 | fp16`. The default is `bf16` for `pose-accuracy` (published protocol) and `fp32` for `pose-perf` (published speed measurement). TF32 is turned off, as in the published evaluation.
- Tags: `f2g-pose-pytorch-<precision>`, plus `-poseonly` without shape completion. `report` adds two F2G-Pose tables to `results/report.md`.

## 6. F2G-Pose on Google Colab

The YOLO detectors are evaluated on the NVIDIA laptop. F2G-Pose, which needs Linux + an NVIDIA GPU and has no laptop yet, runs on Colab with `notebooks/colab_f2g_pose.ipynb` (T4 for free). Open it from Colab (*File → Open notebook → GitHub*, tick private repositories if needed). It:

1. clones the repository (read-only GitHub token in Colab's Secrets if the repository is private);
2. installs F2G-Pose with `scripts/install_f2g.sh`, keeping the weights and, optionally, the built environment (≈ 5–6 GB, one per GPU architecture) in Google Drive, so later sessions skip the 10–15 min install;
3. gets ROPE: full ROPE is ≈ 180 GB (363 scenes), so by default it downloads **10 scenes spread evenly over the 363** (≈ 5.5 GB: `meta`, `color`, `depth`, `mask` per scene, the optional `mask_sam` skipped) and `Meta/real_obj_meta.json` from the official Omni6DPose links (`data_links.json` of Omni6DPoseAPI, as in its `download.ipynb`), once, and keeps them in Drive as one archive (`cache/rope_10scenes.tar`); the scene list is saved in `scenes.txt`. `N_ROPE_SCENES` changes the number; your own copy at `MyDrive/edge-perception/Omni6DPose` is used first if present. Accuracy on a subset differs somewhat from the paper's full-test numbers: compare configurations on the same scenes;
4. runs `pose-accuracy` (`historical` protocol by default, `full` for the paper setting);
5. runs `pose-perf` for each configuration: FP32 / BF16 × original / GPU pre-processing, both modes, with the per-stage times;
6. builds the report.

Results go to `MyDrive/edge-perception/results-f2g-<gpu>/session-<date>/`, one folder per GPU and per session, since Colab gives a different machine each time (the same baseline took 165 ms one day and 176 ms the next), so runs from different machines never mix in one CSV, and every row has `power_mode = colab-<gpu>`. Use them for accuracy, the time split between stages and relative gains; they are not laptop or drone numbers.

### Testing the optimization: `notebooks/colab_f2g_optimization.ipynb`

A shorter notebook for one question: is the optimized F2G-Pose faster and more frugal, at the same accuracy? It reuses the main notebook's Drive caches (environment, weights, `rope_10scenes.tar`, TensorRT engines), adds TensorRT to a cached environment that lacks it, and compares, in one session, `baseline` (FP32, original pre-processing, RADIO in PyTorch) with `optimized` (FP32, outlier filter on the GPU, RADIO as a TensorRT engine).

It first runs `pose-radio-check` and uses, for `optimized`, the fastest RADIO variant whose features match PyTorch (PyTorch FP16 autocast or a TensorRT mode); it stops if none does, so a broken engine costs minutes, not the quota. Then `pose-accuracy` per configuration, then `pose-perf` **interleaved**: `ROUNDS` rounds in which each configuration does `RUNS_PER_ROUND` runs in turn (3 × 2 by default), with a cooldown, so GPU heating and Colab noise affect both alike. The last cell gives mean ± std over runs, change vs the baseline with a Welch t-test, the time per stage, and the Amdahl prediction from the RADIO speed-up vs the measured end-to-end speed-up. Results go to `MyDrive/edge-perception/results-f2g-<gpu>/optimization-<date>/`, tags `f2g-baseline`, `f2g-optimized`.

First run (2026-11-29, all-FP16 engine, `results/colab-tesla-t4/optimization-2026-11-29/`): ×2.28 end to end and −60 % GPU energy per object, but AUC50 29.6 → 18.4, hence the precision modes and the check.

### The same test on Kaggle: `notebooks/kaggle_f2g_optimization.ipynb`

For when the Colab GPU quota is used up. Same experiment and same sections 6–9 (generated from the same source); only the platform parts differ:
- **GPU**: *Settings → Accelerator → GPU T4 ×2* (only the first GPU is measured, `CUDA_VISIBLE_DEVICES=0`). The P100 is refused: Pascal, no Tensor Cores, not supported by recent TensorRT.
- **Internet on** (phone-verified account), and **`GITHUB_TOKEN` in *Add-ons → Secrets***, read with `kaggle_secrets`.
- **No Drive**: results in `/kaggle/working/results-f2g-<gpu>/optimization-<date>/` plus a `.zip`, to download from the *Output* panel. With `SAVE_CACHE`, weights, the ROPE archive and the TensorRT engines go to `/kaggle/working/cache` (≈ 8 GB; `SAVE_ENV` adds the built environment, ≈ 7 GB). In a later session, add that output as an input: the notebook finds `/kaggle/input/*/cache` and skips the downloads and the engine builds.
- **Save & Run All (Commit)** runs the whole notebook in the background (up to 12 h), with the tab closed.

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
- NVML power covers **the whole card** during the measurement window, idle consumption included. To compare configurations, keep the same conditions: same power mode, cooled-down GPU, no other heavy program running in parallel.
- The VisDrone and MOT17 mAPs are for **comparing configurations with each other**. Because of the class mapping, they are not comparable to the official leaderboards of these benchmarks.
- The `threaded` pipeline has only been tested on the Mac (MPS). Its CUDA code (pinned memory, dedicated stream, completion event) still needs to be validated on the NVIDIA laptop.
- For INT8 calibration, use images from **COCO train2017** and never val2017, otherwise the mAP is biased.
- `notebooks/colab_f2g_pose.ipynb` has not been run on Colab yet: its cells were only checked on the Mac (syntax, CLI flags, ROPE folder / archive / fallback logic, the download logic with stubbed files, and the official link format with two real small files).
- `notebooks/colab_f2g_optimization.ipynb` ran once on Colab (2026-11-29) with the all-FP16 engine. The `mixed` / `fp32` modes and `pose-radio-check` have only been tested on the Mac, with a stand-in network and a fake TensorRT module (layer selection, feature comparison, stop on divergence); they need a run on an NVIDIA GPU.
- `--radio-backend tensorrt` has only been tested on the Mac: ONNX export and integration with a timm-style stand-in ViT and a fake engine. Building and running the real engine needs an NVIDIA GPU (Colab or the laptop).
- `pose-accuracy` and `pose-perf` have only been tested on the Mac with a stand-in network (real ROPE sample, real pre-processing and cutoop metrics), and `scripts/install_f2g.sh` has not been run yet on a Linux + NVIDIA machine. Both need a first run on Colab or the RTX laptop.
