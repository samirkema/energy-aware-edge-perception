"""Benchmark harness: accuracy (mAP), latency and energy of object detectors.

Layout:
    datasets.py   frame lists + ground truth converted to COCO format
    detectors.py  Detector interface + Ultralytics implementation
    timing.py     device-aware timer (CUDA events / MPS sync / CPU)
    energy.py     NVML (GPU) and RAPL (CPU) energy meters
    accuracy.py   COCOeval-based mAP
    perf.py       repeated latency / throughput / energy runs
    pose.py       F2G-Pose 6D pose: accuracy (its own evaluator) and latency / energy
    report.py     statistics (mean, CI, paired tests) and plots
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
