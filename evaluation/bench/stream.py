"""Streaming benchmark: frames arrive like a camera, the pipeline may overlap them.

Two arrival modes:
  --fps N  (camera)    frame k arrives at t0 + k/N. A real camera keeps only its latest
                       frame: if a newer frame has already arrived when the pipeline can
                       take frame k, or if `max_inflight` frames are already in the
                       pipeline, frame k is DROPPED. Latency counts from the arrival time,
                       so waiting in front of a busy pipeline is included.
  --fps 0  (saturate)  frames are pushed as fast as the pipeline accepts them (at most
                       `max_inflight` in flight); nothing is dropped. Gives the maximum
                       throughput and the latency under full load.

Per frame: end-to-end latency = completion time - arrival time.
Per run (one row in results/stream_summary.csv): throughput (processed frames / window),
latency mean / median / p95 / p99, drop rate, energy per processed frame, and the share
of each mode an adaptive controller reported (Detections.meta["mode"]).
"""

from __future__ import annotations

import csv
import json
import math
import statistics as st
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import RESULTS_DIR
from .energy import EnergySession
from .perf import preload_frames
from .records import append_row, now, system_info, write_json


class _Collector(threading.Thread):
    """Drains sdet.get() and timestamps each finished frame."""

    def __init__(self, sdet):
        super().__init__(daemon=True)
        self.sdet, self.done, self.inflight = sdet, {}, 0
        self.cv = threading.Condition()
        self.stopping = False
        self.error: BaseException | None = None

    def run(self):
        try:
            while True:
                r = self.sdet.get(timeout=0.05)
                if r is None:
                    if self.stopping:
                        return
                    continue
                t = time.perf_counter()
                with self.cv:
                    self.done[r[0]] = (t, r[1])
                    self.inflight -= 1
                    self.cv.notify_all()
        except BaseException as e:
            self.error = e
            with self.cv:
                self.cv.notify_all()

    def wait_below(self, n: int, deadline: float | None = None) -> bool:
        with self.cv:
            while self.inflight >= n and self.error is None:
                left = None if deadline is None else deadline - time.perf_counter()
                if left is not None and left <= 0:
                    return False
                self.cv.wait(timeout=left if left is not None else 1.0)
        if self.error:
            raise self.error
        return True


def _feed(sdet, col: _Collector, imgs, ids, fps: float, max_inflight: int):
    """Submit frames `ids`; return {frame_id: arrival_time} and the set of dropped ids."""
    arrival, dropped = {}, set()
    t0 = time.perf_counter()
    for k, fid in enumerate(ids):
        if fps > 0:
            t_k, t_next = t0 + k / fps, t0 + (k + 1) / fps
            if (d := t_k - time.perf_counter()) > 0:
                time.sleep(d)
            arrival[fid] = t_k
            # camera semantics: stale frame, or no room in the pipeline -> dropped
            if time.perf_counter() >= t_next or not col.wait_below(max_inflight, deadline=time.perf_counter()):
                dropped.add(fid)
                continue
        else:
            col.wait_below(max_inflight)
            arrival[fid] = time.perf_counter()
        with col.cv:
            col.inflight += 1
        sdet.submit(fid, imgs[fid % len(imgs)])
    col.wait_below(1)  # drain
    return arrival, dropped


def run_stream(
    sdet,
    dataset: str,
    tag: str,
    seq: str | None = None,
    frames: int = 1000,
    warmup: int = 100,
    runs: int = 10,
    preload: int = 300,
    fps: float = 30.0,
    max_inflight: int = 4,
    cooldown: float = 0.0,
    power_mode: str = "default",
    out_dir: Path = RESULTS_DIR,
) -> list[dict]:
    seq, imgs = preload_frames(dataset, seq, preload, f"[stream] {tag}")
    h, w = imgs[0].shape[:2]
    info = sdet.info()
    pipeline = info.get("pipeline", "custom")
    target = f"{fps:g}fps" if fps > 0 else "max"
    energy = EnergySession(sdet.device)
    meta = {"system": system_info(), "detector": info, "energy_sources": energy.sources}
    run_dir = out_dir / "stream" / tag / f"{pipeline}-{target}" / dataset
    write_json(run_dir / "meta.json", meta)

    col = _Collector(sdet)
    col.start()
    rows = []
    try:
        for r in range(1, runs + 1):
            _feed(sdet, col, imgs, range(-warmup, 0), 0, max_inflight)  # warm-up, not recorded
            col.done.clear()

            ids = range(frames)
            energy.start()
            arrival, dropped = _feed(sdet, col, imgs, ids, fps, max_inflight)
            e = energy.stop(run_dir / f"power_{r:02d}.csv")

            per_frame = []
            for fid in ids:
                rec = {"frame": fid, "dropped": int(fid in dropped)}
                if fid in col.done:
                    t_done, det = col.done[fid]
                    rec |= {"latency_ms": (t_done - arrival[fid]) * 1e3, "n_det": len(det), "mode": det.meta.get("mode", "")}
                    rec |= {k: v for k, v in det.stages_ms.items() if v is not None}
                per_frame.append(rec)
            keys = list(dict.fromkeys(k for p in per_frame for k in p))
            with (run_dir / f"run_{r:02d}.csv").open("w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=keys)
                wr.writeheader()
                wr.writerows(per_frame)

            done = [p for p in per_frame if "latency_ms" in p]
            lat = [p["latency_ms"] for p in done]
            t_first = min(arrival.values())
            t_last = max(col.done[p["frame"]][0] for p in done)
            window = t_last - t_first
            n = len(done)
            gpu_j = e["gpu_energy_J"] / n if n and not math.isnan(e["gpu_energy_J"]) else math.nan
            cpu_j = e["cpu_energy_J"] / n if n and not math.isnan(e["cpu_energy_J"]) else math.nan
            measured = [x for x in (gpu_j, cpu_j) if not math.isnan(x)]
            modes = Counter(p["mode"] for p in done if p["mode"])
            row = {
                "timestamp": now(),
                "tag": tag,
                "pipeline": pipeline,
                "target_fps": fps,
                "max_inflight": max_inflight,
                "dataset": dataset,
                "sequence": seq,
                "resolution": f"{w}x{h}",
                "power_mode": power_mode,
                "run": r,
                "frames_offered": frames,
                "frames_processed": n,
                "drop_rate": len(dropped) / frames,
                "throughput_fps": n / window if window > 0 else math.nan,
                "latency_mean_ms": st.mean(lat) if lat else math.nan,
                "latency_std_ms": st.stdev(lat) if len(lat) > 1 else 0.0,
                "latency_median_ms": st.median(lat) if lat else math.nan,
                "latency_p95_ms": float(np.percentile(lat, 95)) if lat else math.nan,
                "latency_p99_ms": float(np.percentile(lat, 99)) if lat else math.nan,
                "energy_gpu_J_per_frame": gpu_j,
                "energy_cpu_J_per_frame": cpu_j,
                "energy_total_J_per_frame": sum(measured) if measured else math.nan,
                "modes": json.dumps({k: v / n for k, v in modes.items()}) if modes else "",
                **{k: v for k, v in e.items() if k not in ("gpu_energy_J", "cpu_energy_J")},
                **{f"info_{k}": v for k, v in info.items()},
            }
            append_row(out_dir / "stream_summary.csv", row)
            rows.append(row)
            print(
                f"  run {r}/{runs} [{pipeline}, {target}]: {row['throughput_fps']:.1f} FPS, "
                f"latency {row['latency_mean_ms']:.1f} ms (p95 {row['latency_p95_ms']:.1f}), "
                f"dropped {row['drop_rate'] * 100:.1f} %",
                flush=True,
            )
            if cooldown and r < runs:
                time.sleep(cooldown)
    finally:
        col.stopping = True
        sdet.close()
        col.join(timeout=5)
    return rows
