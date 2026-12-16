# YOLO TensorRT Test

We study how inference runtime and numerical precision affect **object detection accuracy, speed, and GPU energy**. The same pretrained YOLO11n model runs in four configurations: PyTorch FP32, PyTorch FP16, TensorRT FP16, and TensorRT INT8.

For teammates reading the project, start with [Implementation](#implementation). Installation is only needed to run experiments.

# Install

**Hardware:** a compatible NVIDIA RTX GPU on Ubuntu 22.04/24.04 x86_64. RTX 4060 is our next test machine, not a restriction in the code. The current runner uses one visible GPU at index 0. Other RTX models require compatible drivers, the pinned PyTorch/TensorRT packages, and enough GPU memory; they have not all been tested. See [GPU compatibility](docs/ubuntu.md#gpu-compatibility).

From a fresh Ubuntu terminal:

```bash
sudo apt update
sudo apt install -y git curl python3-venv libgl1 libglib2.0-0
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/samirkema/energy-aware-edge-perception.git
cd energy-aware-edge-perception/detector_tensorrt
nvidia-smi
bash scripts/setup_ubuntu.sh
```

Setup creates `.venv` with Python 3.10, PyTorch 2.14.1 (CUDA 13), Ultralytics 8.4.218, and TensorRT 10.9 (CUDA 12 libraries). It also checks clocks and GPU initialization. Allow about 20 GB of disk space; initial downloads take time. [Environment details and troubleshooting](docs/ubuntu.md).

# Quick start

From the repository folder, first run a smoke test:

```bash
bash scripts/run_all.sh --label smoke --smoke
```

This checks the complete workflow using 20 images for accuracy and one performance repeat. It still downloads the dataset and builds engines; its results are for testing the workflow.

After it succeeds, run the full experiment:

```bash
bash scripts/run_all.sh --label desktop-rtx4060
```

`--label` only names the output folder; change it to describe the machine being tested. Engines are rebuilt on that machine.

Open `results/desktop-rtx4060-TIMESTAMP/figures/comparison.png` and `summary.csv`. Raw timings, power traces, environment versions, and engine settings are saved in the same folder. To regenerate plots:

```bash
source scripts/env.sh
python benchmark.py report --run "$(cat results/LATEST)"
```

# Implementation

## What we compare

| Configuration | Role in the experiment |
|---|---|
| PyTorch FP32 | Baseline with 32-bit floating point |
| PyTorch FP16 | Effect of 16-bit floating point in the same runtime |
| TensorRT FP16 | Effect of compiling the model with TensorRT |
| TensorRT INT8 | Speed/accuracy tradeoff from 8-bit integer quantization |

We reuse a pretrained model without training it. TensorRT builds an optimized engine from the exported model. The project provides the experiment runner, measurement checks, and comparison plots; model inference and compilation use existing libraries. A research contribution beyond this deployment comparison remains to be defined.

## Data and measurements

1. **Prepare:** download YOLO11n weights, COCO val2017, annotations, and 512 separate COCO training images for INT8 calibration.
2. **Build:** export FP16/INT8 TensorRT engines on the current GPU, using 640 x 640 input and batch size 1.
3. **Accuracy:** evaluate all 5,000 validation images. COCO mAP50-95 measures detection quality across box-overlap thresholds.
4. **Speed:** preload 300 images, warm up, then measure at least 1,000 predictions and 30 seconds per repeat. Run five repeats per configuration in rotated order. Report FPS and latency; error bars show mean +/- sample standard deviation across runs.
5. **Energy:** sample GPU power and the cumulative energy counter. Report joules per image only when consistency checks pass; failed readings stay unavailable.

FPS includes prediction, preprocessing, transfers, postprocessing, and measurement overhead. It excludes image decoding and saved-output writing. Clock disagreement stops the experiment. [Full measurement protocol](docs/protocol.md).

Default calibration differs from the earlier AgiBot calibration. To match it, copy the original 512 images into `data/agibot-calibration/` and append `--calibration-dir data/agibot-calibration` to the run command. Keep results from different hardware, calibration sets, or protocols separate.

## Current progress

*Status written on 2026-11-29. The detector results reported in the paper, with energy computed as mean GPU power × time, are in [`results/yolo-rtx5060/`](../results/yolo-rtx5060/README.md).*

- **Completed on the RTX 5060 laptop:** video inference, four-configuration COCO accuracy/speed experiments, and initial comparison plots in the earlier workflow.
- **Measurement problem:** laptop energy readings contained impossible spikes; later clock checks disagreed. Energy conclusions are unavailable, and speed measurements need validation.
- **Prepared here:** portable Ubuntu setup, automatic data/engine preparation, repeated measurements, and plots. Eight CPU tests, syntax checks, a fresh clone, and synthetic plot rendering passed locally.
- **Next:** validate installation and the complete run on the RTX 4060 PC. This repository has not yet completed that GPU run; desktop results do not establish laptop energy savings.

## Code map

| File or folder | Responsibility |
|---|---|
| `benchmark.py` | Run stages in separate processes and save experiment settings |
| `scripts/` | Ubuntu setup, environment activation, run command, detector wrapper |
| `workflow/data.py` | Download, verify, and record dataset/calibration inputs |
| `workflow/worker.py`, `evaluation/bench/` | Engine export, object detection, accuracy, and timing |
| `workflow/health.py`, `workflow/energy_check.py` | Clock checks and GPU energy diagnostics |
| `workflow/plots.py`, `tests/` | Summaries, figures, and measurement-logic tests |

Git tracks source and setup files. Datasets, weights, engines, results, and environments are generated locally and ignored. [Code provenance](NOTICE.md).
