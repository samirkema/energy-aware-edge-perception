#!/usr/bin/env bash
# Source this file; it only configures the current shell.
benchmark_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$benchmark_root/.venv/bin/activate"
export YOLO_AUTOINSTALL=false
export YOLO_CONFIG_DIR="$benchmark_root/.cache/ultralytics"
# TensorRT CUDA 12 and PyTorch CUDA 13 ship separate runtime libraries.
benchmark_libs="$(python -c 'import site; from pathlib import Path; roots=[Path(p) for p in site.getsitepackages()]; print(":".join(str(p) for r in roots for pattern in ("nvidia/*/lib", "tensorrt_libs", "tensorrt_cu12_libs") for p in sorted(r.glob(pattern)) if p.is_dir()))')"
export LD_LIBRARY_PATH="$benchmark_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$benchmark_root:$benchmark_root/evaluation${PYTHONPATH:+:$PYTHONPATH}"
unset benchmark_root benchmark_libs
