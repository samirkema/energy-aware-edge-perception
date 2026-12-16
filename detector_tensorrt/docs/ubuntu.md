# Ubuntu environment

Use Ubuntu **22.04 or 24.04, x86_64**, a compatible NVIDIA RTX GPU and an operational NVIDIA driver. Allow about 20 GB free for environment, downloads, model builds and raw results. Native Ubuntu is preferred for final validation; WSL2 is still usable after clock and telemetry checks.

## GPU compatibility

RTX 4060 is the next validation target, not a required model. The code checks CUDA availability and TensorRT initialization, not the GPU name. `--label desktop-rtx4060` only names the result directory.

- The runner expects one visible NVIDIA GPU at index 0, with no device remapping. It is not a multi-GPU benchmark.
- The GPU and driver must support both the pinned PyTorch CUDA 13 wheel and TensorRT 10.9 with CUDA 12 libraries. Hardware support does not prove this entire workflow has been tested on every RTX card. Consult NVIDIA's [TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/support-matrix.html), selecting version 10.9, and its [release limitations](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.9.0.html).
- Engines are built locally for the current GPU/runtime. Do not transfer the laptop's engine files to another machine.
- Energy additionally requires usable NVML power and cumulative-counter readings. The current diagnostic rejects power above 500 W; that threshold needs review for higher-power cards and is not a universal RTX power limit.
- GPU memory must accommodate export and inference. The 2 GiB TensorRT workspace setting is only one part of total memory usage.

## Driver first

```bash
nvidia-smi
```

If it fails on native Ubuntu, install the appropriate NVIDIA driver through Ubuntu's **Software & Updates → Additional Drivers**, then restart. On WSL, use the Windows NVIDIA driver; do not install a Linux display driver inside WSL. The CUDA 13 PyTorch wheel requires a compatible driver. Setup reports initialization errors instead of modifying the driver.

## Environment

`bash scripts/setup_ubuntu.sh` creates `.venv` using uv-managed Python 3.10 and installs:

| Component | Pin / purpose |
|---|---|
| PyTorch / torchvision | 2.14.1 / 0.29.1, official CUDA 13.0 wheels |
| Ultralytics | 8.4.218, same YOLO interface as the laptop |
| TensorRT | 10.9.0.34 CUDA 12 Python runtime/builder libraries |
| CUDA 12 libraries | runtime 12.8.90, cuBLAS 12.8.4.1, NVRTC 12.8.93, for TensorRT |
| Evaluation | pycocotools, NumPy, OpenCV, matplotlib, PyYAML, NVML bindings |

Direct dependencies are pinned; the resolved full dependency list is captured in every run. `scripts/env.sh` activates this environment and exposes pip-installed NVIDIA libraries. No system CUDA compiler is needed for this Python export/evaluation workflow. The optional `trtexec` binary from the old step 19 requires the separate TAR SDK and is not part of the automatic run.

If `libnvinfer`/`libcudart` cannot be found, run from a fresh terminal with `source scripts/env.sh`; do not mix in an unrelated TensorRT installation. If a pinned package cannot be downloaded, retain the error rather than silently upgrading it.

## Measurement checks

```bash
source scripts/env.sh
python benchmark.py doctor
```

This compares `perf_counter`, UTC and Linux `CLOCK_MONOTONIC_RAW` over ten seconds, then checks CUDA and TensorRT builder creation. More than 1% disagreement blocks benchmarks. Agreement is a consistency screen, not independent clock calibration.

If clocks disagree, save the diagnostic, restart the machine and repeat this check before any large run. If the disagreement persists, investigate the host/VM clock configuration. If energy is unavailable but clocks pass, the benchmark can still produce accuracy/FPS and explicitly missing energy.

Official references: [PyTorch wheels](https://pytorch.org/get-started/previous-versions/), [TensorRT pip package](https://pypi.org/project/tensorrt-cu12/10.9.0.34/), [TensorRT installation](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/installing-tensorrt/installing.html), [WSL limitations](https://docs.nvidia.com/cuda/wsl-user-guide/), [uv installation](https://docs.astral.sh/uv/getting-started/installation/).
