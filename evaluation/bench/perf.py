"""Latency / throughput / energy, repeated runs (protocol of the proposal, section 6).

For each run:
  1. `warmup` frames are processed and discarded;
  2. `frames` frames are timed one by one (CUDA events + wall clock) while the energy
     meters (NVML / RAPL) cover exactly that window;
  3. one row per run goes to results/perf_summary.csv, per-frame timings to
     results/perf/<tag>/<dataset>/run_XX.csv.

Frames are decoded into RAM before timing (`preload` consecutive frames, cycled), so the
numbers cover the model (pre-processing + inference + post-processing), not disk I/O.
"""

from __future__ import annotations

import csv
import math
import statistics as st
import time
from pathlib import Path

import cv2
import numpy as np

from . import RESULTS_DIR
from .datasets import frame_paths
from .energy import EnergySession
from .records import append_row, now, system_info, write_json
from .timing import FrameTimer


def _pct(values, q):
    return float(np.percentile(values, q)) if values else math.nan


def _per_frame(total_j, n):
    return total_j / n if n and not math.isnan(total_j) else math.nan


def preload_frames(dataset: str, seq: str | None, preload: int, label: str):
    """Decode `preload` consecutive frames into RAM; return (sequence name, images)."""
    paths = frame_paths(dataset, seq)[:preload]
    seq = seq or ("val2017" if dataset == "coco" else paths[0].parent.name)
    if dataset == "mot17":
        seq = paths[0].parent.parent.name
    print(f"{label} on {dataset}/{seq}: preloading {len(paths)} frames...", flush=True)
    return seq, [cv2.imread(str(p)) for p in paths]


def run(
    detector,
    dataset: str,
    tag: str,
    seq: str | None = None,
    frames: int = 1000,
    warmup: int = 100,
    runs: int = 10,
    preload: int = 300,
    cooldown: float = 0.0,
    power_mode: str = "default",
    out_dir: Path = RESULTS_DIR,
) -> list[dict]:
    seq, imgs = preload_frames(dataset, seq, preload, f"[perf] {tag}")
    h, w = imgs[0].shape[:2]

    timer = FrameTimer(detector.device)
    energy = EnergySession(detector.device)
    meta = {"system": system_info(), "detector": detector.info(), "energy_sources": energy.sources}
    run_dir = out_dir / "perf" / tag / dataset
    write_json(run_dir / "meta.json", meta)
    if not (energy.sources["gpu"] or energy.sources["cpu_rapl"]):
        print("[perf] no energy meter available on this machine: energy columns will be NaN")

    rows = []
    for r in range(1, runs + 1):
        for i in range(warmup):
            detector.predict(imgs[i % len(imgs)])
        timer.sync()

        per_frame = []
        energy.start()
        t0 = time.perf_counter()
        for i in range(frames):
            img = imgs[(warmup + i) % len(imgs)]
            det, wall, evt = timer.measure(detector.predict, img)
            per_frame.append({"frame": i, "wall_ms": wall, "cuda_ms": evt, "n_det": len(det), **det.stages_ms})
        timer.sync()
        total_s = time.perf_counter() - t0
        e = energy.stop(run_dir / f"power_{r:02d}.csv")

        with (run_dir / f"run_{r:02d}.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(per_frame[0]))
            wr.writeheader()
            wr.writerows(per_frame)

        lat = [p["wall_ms"] for p in per_frame]
        evt = [p["cuda_ms"] for p in per_frame if p["cuda_ms"] is not None]

        def stage(k):
            v = [p[k] for p in per_frame if p.get(k) is not None]
            return st.mean(v) if v else math.nan

        gpu_j = _per_frame(e["gpu_energy_J"], frames)
        cpu_j = _per_frame(e["cpu_energy_J"], frames)
        measured = [x for x in (gpu_j, cpu_j) if not math.isnan(x)]
        total_j = sum(measured) if measured else math.nan
        row = {
            "timestamp": now(),
            "tag": tag,
            "dataset": dataset,
            "sequence": seq,
            "resolution": f"{w}x{h}",
            "power_mode": power_mode,
            "run": r,
            "frames": frames,
            "warmup": warmup,
            "latency_mean_ms": st.mean(lat),
            "latency_std_ms": st.stdev(lat) if len(lat) > 1 else 0.0,
            "latency_median_ms": st.median(lat),
            "latency_p95_ms": _pct(lat, 95),
            "latency_p99_ms": _pct(lat, 99),
            "cuda_event_mean_ms": st.mean(evt) if evt else math.nan,
            "pre_mean_ms": stage("pre_ms"),
            "infer_mean_ms": stage("infer_ms"),
            "post_mean_ms": stage("post_ms"),
            "fps": frames / total_s,
            "energy_gpu_J_per_frame": gpu_j,
            "energy_cpu_J_per_frame": cpu_j,
            "energy_total_J_per_frame": total_j,
            "detections_mean": st.mean(p["n_det"] for p in per_frame),
            **{k: v for k, v in e.items() if k not in ("gpu_energy_J", "cpu_energy_J")},
            **{f"info_{k}": v for k, v in meta["detector"].items()},
        }
        append_row(out_dir / "perf_summary.csv", row)
        rows.append(row)
        ej = "" if math.isnan(total_j) else f", {total_j * 1e3:.1f} mJ/frame"
        print(
            f"  run {r}/{runs}: {row['latency_mean_ms']:.2f} ± {row['latency_std_ms']:.2f} ms, "
            f"p95 {row['latency_p95_ms']:.2f} ms, {row['fps']:.1f} FPS{ej}",
            flush=True,
        )
        if cooldown and r < runs:
            time.sleep(cooldown)
    return rows
