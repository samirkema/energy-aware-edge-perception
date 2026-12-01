"""F2G-Pose (6D object pose from RGB-D): accuracy and latency / energy.

F2G-Pose lives in models/F2G-Pose (its own repository). This module wraps it so it is
measured with the same protocol and result files as the detectors:

  accuracy  runs F2G-Pose's own evaluator (`f2g_pose.evaluate`, cutoop metrics), so the
            numbers are comparable with the published ones (AUC25/50/75 of 3D IoU,
            VUS at 5°/10° x 2/5 cm, mean rotation / translation error). One row per call
            goes to results/pose_accuracy_summary.csv; F2G-Pose's full output (manifests,
            raw predictions, per_category.csv, metrics.json) to
            results/pose/accuracy/<tag>__<split>-<protocol>-<time>/.

  perf      repeated runs, one object at a time, as in perf.py: warm-up discarded, then
            `frames` objects timed while NVML / RAPL cover exactly that window. Each frame
            is split into stages:
                pre_ms     CPU: crop, back-projection, outlier removal (f2g_pose.preprocess)
                upload_ms  host -> GPU copy of the observation
                model_ms   network (CUDA events on NVIDIA)
                post_ms    rotation decoding, copy back to the host
            latency = the sum, i.e. RGB-D in, pose out. One row per run in
            results/pose_perf_summary.csv, per-frame timings in
            results/pose/perf/<tag>/<split>/run_XX.csv.

Data: by default the bundled ROPE sample (one teapot, models/F2G-Pose/examples/rope),
enough to check that everything runs. For real numbers pass --data-root with the
Omni6DPose ROPE (or SOPE) folder.

F2G-Pose needs Linux, an NVIDIA GPU and its compiled CUDA extensions: install it with
scripts/install_f2g.sh (official guide: models/F2G-Pose/docs/INSTALL.md). It does not run
on the Mac.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics as st
import sys
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT, RESULTS_DIR
from .energy import EnergySession
from .records import append_row, now, system_info, write_json

F2G_ROOT = PROJECT_ROOT / "models" / "F2G-Pose"
EXAMPLE = F2G_ROOT / "examples" / "rope"
EXAMPLE_DATA = dict(
    data_root=EXAMPLE / "raw" / "ROPE",
    object_meta=EXAMPLE / "raw" / "Meta" / "real_obj_meta.json",
    manifest=EXAMPLE / "sample_manifest.jsonl",
)


def import_f2g():
    """Make `f2g_pose` importable: installed package, or the local clone's src/."""
    try:
        import f2g_pose  # noqa: F401
    except ImportError:
        src = F2G_ROOT / "src"
        if not src.is_dir():
            raise SystemExit(f"F2G-Pose not found: clone it into {F2G_ROOT}")
        sys.path.insert(0, str(src))
    import f2g_pose

    return f2g_pose


def radio_paths(repository=None, checkpoint=None) -> tuple[str | None, str | None]:
    """RADIO source and weights: given paths, else $F2G_RADIO_*, else where scripts/install_f2g.sh puts them."""
    import os

    repo = repository or os.getenv("F2G_RADIO_REPOSITORY") or F2G_ROOT / "third_party_local" / "RADIO"
    ckpt = checkpoint or os.getenv("F2G_RADIO_CHECKPOINT") or F2G_ROOT / "weights" / "radio-v2.5-l_half.pth.tar"
    return str(repo), str(ckpt)


def resolve_data(split: str, data_root, object_meta, manifest) -> tuple[Path, Path | None, Path | None]:
    """Default to the bundled ROPE sample when no dataset is given."""
    if data_root is None:
        if split != "rope":
            raise SystemExit("--data-root is required for SOPE")
        print(f"[pose] no --data-root: using the bundled ROPE sample ({EXAMPLE.relative_to(PROJECT_ROOT)})")
        return EXAMPLE_DATA["data_root"], Path(object_meta or EXAMPLE_DATA["object_meta"]), Path(manifest or EXAMPLE_DATA["manifest"])
    return Path(data_root), Path(object_meta) if object_meta else None, Path(manifest) if manifest else None


def make_tag(precision: str, pose_only: bool = False, tag: str | None = None, prep: str = "cpu", radio: str = "pytorch",
             trt_mode: str = "mixed") -> str:
    """-radiotrt-<mode> for a TensorRT RADIO (results of 2026-11-29 tagged plain -radiotrt used the fp16 mode)."""
    return tag or (f"f2g-pose-pytorch-{precision}{'-poseonly' if pose_only else ''}{'-gpuprep' if prep == 'gpu' else ''}"
                   f"{f'-radiotrt-{trt_mode}' if radio == 'tensorrt' else ''}{'-radiofp16' if radio == 'pytorch-fp16' else ''}")


def check_observations(samples, image_size: int = 336, n: int = 8) -> list:
    """F2G-Pose inputs (prepared objects) for the TensorRT vs PyTorch feature check."""
    from f2g_pose.preprocess import prepare

    return [prepare(rgb, depth, K, mask, 1.0, seed=seed, image_size=image_size) for rgb, depth, K, mask, seed in list(samples)[:n]]


def use_radio_fp16(est, samples=(), min_cosine: float | None = None, observations=None) -> dict:
    """Run RADIO under FP16 autocast in PyTorch (the rest of F2G-Pose unchanged), checked against FP32 on up to
    8 samples: stops with an error if the features differ (min cosine below min_cosine, default 0.99).

    On a Tesla T4 (2026-11-29): RADIO 88.7 -> 27.4 ms per object, feature cosine 1.000 vs FP32."""
    import torch

    from .pose_trt import MIN_COSINE, _compare_features, _features, worst_cosine

    radio = est.model.base_model.radio_encoder
    original = radio.forward_intermediates

    def forward_fp16(x, indices=None, **kw):
        with torch.autocast("cuda", dtype=torch.float16):
            final, feats = original(x, indices=indices, **kw)
        return final, [f.float() for f in feats]

    obs = observations if observations is not None else check_observations(samples, est.config.get("image_size", 336))
    info = {"radio_backend": "pytorch-fp16"}
    if obs:
        info["check"] = _compare_features(_features(original, obs, est.device), _features(forward_fp16, obs, est.device))
        worst = worst_cosine(info["check"])
        limit = MIN_COSINE if min_cosine is None else min_cosine
        print(f"[radio-fp16] FP16 autocast vs FP32 RADIO features on {len(obs)} objects: min cosine {worst:.5f}")
        if limit > 0 and worst < limit:
            raise RuntimeError(f"RADIO FP16 autocast features differ from FP32 (min cosine {worst:.4f} < {limit})")
    radio.forward_intermediates = forward_fp16
    est._radio_trt_info = info
    return info


def use_radio_tensorrt(est, samples=(), max_batch: int = 1, mode: str = "mixed", min_cosine: float | None = None) -> dict:
    """Swap RADIO for a TensorRT engine (bench/pose_trt.py), checked against PyTorch on up to 8 samples:
    stops with an error if the features differ (min cosine below min_cosine, default 0.99)."""
    from .pose_trt import MIN_COSINE, enable

    obs = check_observations(samples, est.config.get("image_size", 336))
    return enable(est, max_batch=max_batch, check_observations=obs, mode=mode,
                  min_cosine=MIN_COSINE if min_cosine is None else min_cosine)


def disable_tf32() -> None:
    """Settings of the published evaluation: no TF32 in CUDA matmuls."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False


def load_estimator(checkpoint, radio_repository=None, radio_checkpoint=None, device="cuda:0", seed=0):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("[pose] F2G-Pose needs an NVIDIA GPU (CUDA) and its compiled extensions: run this on the NVIDIA laptop")
    import_f2g()
    from f2g_pose.estimator import PoseEstimator

    disable_tf32()
    radio_repository, radio_checkpoint = radio_paths(radio_repository, radio_checkpoint)
    return PoseEstimator(checkpoint, radio_repository=radio_repository, radio_checkpoint=radio_checkpoint, device=device, seed=seed)


# --------------------------------------------------------------------------- accuracy
def evaluate(
    checkpoint,
    tag: str,
    split: str = "rope",
    protocol: str = "full",
    data_root=None,
    object_meta=None,
    manifest=None,
    precision: str = "bf16",
    batch_size: int = 32,
    limit: int | None = None,
    workers: int = 4,
    metric_workers: int = 4,
    radio_repository=None,
    radio_checkpoint=None,
    device: str = "cuda:0",
    seed: int = 0,
    radio_backend: str = "pytorch",
    radio_trt_mode: str = "mixed",
    radio_min_cosine: float | None = None,
    out_dir: Path = RESULTS_DIR,
) -> dict:
    import torch

    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("[pose] F2G-Pose needs an NVIDIA GPU (CUDA) and its compiled extensions: run this on the NVIDIA laptop")
    import_f2g()
    from f2g_pose.evaluate import evaluate as f2g_evaluate

    disable_tf32()
    radio_repository, radio_checkpoint = radio_paths(radio_repository, radio_checkpoint)
    data_root, object_meta, manifest = resolve_data(split, data_root, object_meta, manifest)
    run_dir = out_dir / "pose" / "accuracy" / f"{tag}__{split}-{protocol}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    args = Namespace(
        checkpoint=str(checkpoint), config=None, radio_repository=radio_repository, radio_checkpoint=radio_checkpoint,
        device=device, cache_dir=None, seed=seed, output=str(run_dir), precision=precision,
        data_root=str(data_root), object_meta=str(object_meta) if object_meta else None,
        workers=workers, batch_size=batch_size, limit=None if manifest else limit,
        split=split, protocol=protocol, metric_workers=metric_workers,
        manifest=str(manifest) if manifest else None, metadata_exclusions=None, shard_count=1, shard_index=0,
    )
    if radio_backend in ("tensorrt", "pytorch-fp16"):
        # F2G-Pose's evaluator builds its own PoseEstimator: hand it one whose RADIO is swapped
        import f2g_pose.estimator as f2g_estimator

        from .pose_trt import MIN_COSINE, enable

        # 8 objects of the same split to check the features before the (long) evaluation
        obs = check_observations(preload_samples(split, data_root, manifest, 8, seed))
        original = f2g_estimator.PoseEstimator

        class _RadioTRT(original):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                if radio_backend == "pytorch-fp16":
                    use_radio_fp16(self, min_cosine=radio_min_cosine, observations=obs)
                else:
                    enable(self, max_batch=max(1, min(batch_size, 32)), check_observations=obs, mode=radio_trt_mode,
                           min_cosine=MIN_COSINE if radio_min_cosine is None else radio_min_cosine)

        f2g_estimator.PoseEstimator = _RadioTRT
        try:
            f2g_evaluate(args)
        finally:
            f2g_estimator.PoseEstimator = original
    else:
        f2g_evaluate(args)

    m = json.loads((run_dir / "metrics.json").read_text())
    c = m["class_means"]
    iou_auc, pose_auc = c["iou_auc"], c["pose_auc"]
    row = {
        "timestamp": now(),
        "tag": tag,
        "split": split,
        "protocol": protocol,
        "precision": precision,
        "radio_backend": f"tensorrt-{radio_trt_mode}" if radio_backend == "tensorrt" else radio_backend,  # pytorch | pytorch-fp16
        "is_full_test": m["is_full_test"],
        "samples": m["sample_count"],
        "classes": m["occurred_classes"],
        "excluded": m["excluded_count"],
        "AUC25": 100 * iou_auc[0],
        "AUC50": 100 * iou_auc[1],
        "AUC75": 100 * iou_auc[2],
        "VUS_5deg_2cm": 100 * pose_auc[0],
        "VUS_5deg_5cm": 100 * pose_auc[1],
        "VUS_10deg_2cm": 100 * pose_auc[2],
        "VUS_10deg_5cm": 100 * pose_auc[3],
        "rotation_err_deg": c["deg_mean"],
        "translation_err_cm": c["sht_mean"],
        "elapsed_s": m["elapsed_s"],
        "output": str(run_dir.relative_to(PROJECT_ROOT)) if run_dir.is_relative_to(PROJECT_ROOT) else str(run_dir),
    }
    append_row(out_dir / "pose_accuracy_summary.csv", row)
    return row


# --------------------------------------------------------------------------- perf inputs
def load_records(split: str, data_root: Path, manifest: Path | None, limit: int | None, seed: int = 0) -> list[dict]:
    import_f2g()
    from f2g_pose.data import build_manifest

    if manifest:
        records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        return records[:limit] if limit else records
    return build_manifest(data_root, split, "full", seed, limit)[0]


def raw_inputs(data_root: Path, record: dict, seed: int = 0) -> tuple:
    """(rgb, depth_m, K, mask, sample_seed) for one object, exactly as f2g_pose.data.PoseDataset builds them."""
    import_f2g()
    from f2g_pose.data import load_frame

    rgb, depth, mask, meta = load_frame(str(data_root / record["frame"]))
    obj = next(o for o in meta.objects if str(o.meta.oid) == record["object_id"] and o.mask_id == record["mask_id"])
    intr = meta.camera.intrinsics
    f = rgb.shape[0] / intr.height
    K = np.array([[intr.fx * f, 0, intr.cx * f], [0, intr.fy * f, intr.cy * f], [0, 0, 1]], np.float32)
    sid = f"{seed}:{record['frame']}:{record['object_id']}:{record['mask_id']}"
    sample_seed = int.from_bytes(hashlib.sha256(sid.encode()).digest()[:8], "little")
    return rgb, depth, K, (mask == obj.mask_id).astype(np.uint8), sample_seed


def preload_samples(split, data_root, manifest, preload: int, seed: int = 0) -> list[tuple]:
    records = load_records(split, data_root, manifest, preload, seed)
    print(f"[pose] preloading {len(records)} object(s) from {data_root}...", flush=True)
    samples = []
    for r in records:
        try:
            samples.append(raw_inputs(data_root, r, seed))
        except (OSError, ValueError, KeyError, StopIteration) as e:
            print(f"[pose] skipped {r['frame']} {r['object_id']}: {e}")
    if not samples:
        raise SystemExit("[pose] no usable sample")
    return samples


# --------------------------------------------------------------------------- perf
class _Clock:
    """Wall-clock stages, with the device queue drained at each boundary; CUDA events around the network."""

    def __init__(self, device: str):
        import torch

        self.torch = torch
        self.cuda = str(device).startswith("cuda")
        if self.cuda:
            self.ev0, self.ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()


class StageTimer:
    """Times the big blocks of the network on every call, with CUDA events (no extra synchronisation).

        radio_ms        RADIO v2.5-L backbone (frozen ViT-L, 3 intermediate layers)
        fusion_ms       fusion of the 3 RADIO feature maps
        dgcnn_ms        DGCNN grouper: point tokens (k-NN graphs, furthest point sampling)
        transformer_ms  8-block Mixture-of-Experts point transformer
        heads_ms        the rest: feature gather, global feature, pose/size heads, shape decoder
    """

    STAGES = {
        "radio_ms": ("radio_encoder", "forward_intermediates"),
        "fusion_ms": ("radio_fusion_net", "forward"),
        "dgcnn_ms": ("grouper", "forward"),
        "transformer_ms": ("encoder", "forward"),
    }

    def __init__(self, model, cuda: bool):
        import torch

        self.torch, self.cuda, self.calls = torch, cuda, []
        base = getattr(model, "base_model", None)
        self.keys = []
        for key, (attr, method) in self.STAGES.items():
            module = getattr(base, attr, None)
            if module is not None and hasattr(module, method):
                setattr(module, method, self._wrap(key, getattr(module, method)))
                self.keys.append(key)

    def _wrap(self, key, fn):
        def timed(*args, **kwargs):
            if self.cuda:
                e0, e1 = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True)
                e0.record()
                out = fn(*args, **kwargs)
                e1.record()
                self.calls.append((key, e0, e1))
            else:
                t = time.perf_counter()
                out = fn(*args, **kwargs)
                self.calls.append((key, t, time.perf_counter()))
            return out

        return timed

    def collect(self) -> dict:
        """Per-stage milliseconds of the last frame (call after the device is synchronised)."""
        out = dict.fromkeys(self.keys, 0.0)
        for key, a, b in self.calls:
            out[key] += a.elapsed_time(b) if self.cuda else (b - a) * 1e3
        self.calls = []
        return out


def stage_timer(est, cuda: bool) -> StageTimer:
    if getattr(est, "_stage_timer", None) is None:  # wrap the modules once per estimator
        est._stage_timer = StageTimer(est.model, cuda)
    return est._stage_timer


def _frame(est, clock: _Clock, sample, pose_only: bool, precision: str, prep: str = "cpu", stages: StageTimer | None = None) -> dict:
    import torch
    from f2g_pose.geometry import compute_rotation_matrix_from_ortho6d
    from f2g_pose.preprocess import prepare

    rgb, depth, K, mask, seed = sample
    image_size = est.config.get("image_size", 336)
    t0 = time.perf_counter()
    if prep == "gpu":
        from .pose_prep import prepare as prepare_gpu

        obs = prepare_gpu(rgb, depth, K, mask, 1.0, seed=seed, image_size=image_size, device=est.device)
    else:
        obs = prepare(rgb, depth, K, mask, 1.0, seed=seed, image_size=image_size)
    t1 = time.perf_counter()
    x = obs.tensors(est.device)
    clock.sync()
    t2 = time.perf_counter()
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16, enabled=clock.cuda and precision != "fp32"
    ):
        if clock.cuda:
            clock.ev0.record()
        ret = est.model(*x, return_shape=not pose_only)
        if clock.cuda:
            clock.ev1.record()
        clock.sync()
    t3 = time.perf_counter()
    R = compute_rotation_matrix_from_ortho6d(ret[2].float()).cpu().numpy()[0]
    t = ret[3].float().cpu().numpy()[0] + obs.center
    size = ret[4].float().cpu().numpy()[0]
    if ret[1] is not None:
        ret[1].float().cpu().numpy()
    t4 = time.perf_counter()
    if not all(np.isfinite(v).all() for v in (R, t, size)):
        raise RuntimeError("F2G-Pose produced a nonfinite pose")
    model_cuda = clock.ev0.elapsed_time(clock.ev1) if clock.cuda else None
    per_stage = stages.collect() if stages else {}
    if per_stage:
        per_stage["heads_ms"] = (model_cuda if model_cuda is not None else (t3 - t2) * 1e3) - sum(per_stage.values())
    return {
        "latency_ms": (t4 - t0) * 1e3,
        "pre_ms": (t1 - t0) * 1e3,
        "upload_ms": (t2 - t1) * 1e3,
        "model_ms": (t3 - t2) * 1e3,
        "model_cuda_ms": model_cuda,
        **per_stage,
        "post_ms": (t4 - t3) * 1e3,
        "points": len(obs.points),
    }


def _mean(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return st.mean(v) if v else math.nan


def run_perf(
    est,
    samples: list[tuple],
    tag: str,
    split: str,
    frames: int = 500,
    warmup: int = 30,
    runs: int = 10,
    precision: str = "fp32",
    pose_only: bool = False,
    prep: str = "cpu",
    stages: bool = True,
    cooldown: float = 0.0,
    power_mode: str = "default",
    out_dir: Path = RESULTS_DIR,
) -> list[dict]:
    """prep: 'cpu' = original F2G-Pose pre-processing, 'gpu' = outlier filter on the GPU (bench/pose_prep.py).
    stages: time RADIO / fusion / DGCNN / transformer / heads inside the network."""
    import torch

    device = str(est.device)
    clock = _Clock(device)
    timer = stage_timer(est, clock.cuda) if stages else None
    energy = EnergySession(device)
    info = {
        "model": "f2g-pose",
        "backend": "pytorch",
        "precision": precision,
        "mode": "pose-only" if pose_only else "pose+shape",
        "preprocessing": prep,
        "radio_backend": getattr(est, "_radio_trt_info", {}).get("radio_backend", "pytorch"),
        "checkpoint": str(getattr(est, "checkpoint", "")),
        "image_size": est.config.get("image_size", 336),
    }
    meta = {"system": system_info(), "model": info, "energy_sources": energy.sources, "samples": len(samples),
            "radio_trt": getattr(est, "_radio_trt_info", None)}
    run_dir = out_dir / "pose" / "perf" / tag / split
    write_json(run_dir / "meta.json", meta)
    if not (energy.sources["gpu"] or energy.sources["cpu_rapl"]):
        print("[pose] no energy meter available on this machine: energy columns will be NaN")

    rows = []
    for r in range(1, runs + 1):
        for i in range(warmup):
            _frame(est, clock, samples[i % len(samples)], pose_only, precision, prep, timer)
        clock.sync()
        if clock.cuda:
            torch.cuda.reset_peak_memory_stats(est.device)

        per_frame = []
        energy.start()
        t0 = time.perf_counter()
        for i in range(frames):
            per_frame.append({"frame": i, **_frame(est, clock, samples[(warmup + i) % len(samples)], pose_only, precision, prep, timer)})
        total_s = time.perf_counter() - t0
        e = energy.stop(run_dir / f"power_{r:02d}.csv")

        with (run_dir / f"run_{r:02d}.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(per_frame[0]))
            wr.writeheader()
            wr.writerows(per_frame)

        lat = [p["latency_ms"] for p in per_frame]
        model = [p["model_cuda_ms"] if p["model_cuda_ms"] is not None else p["model_ms"] for p in per_frame]
        gpu_j = e["gpu_energy_J"] / frames if not math.isnan(e["gpu_energy_J"]) else math.nan
        cpu_j = e["cpu_energy_J"] / frames if not math.isnan(e["cpu_energy_J"]) else math.nan
        measured = [x for x in (gpu_j, cpu_j) if not math.isnan(x)]
        row = {
            "timestamp": now(),
            "tag": tag,
            "split": split,
            "samples": len(samples),
            "mode": info["mode"],
            "preprocessing": prep,
            "radio_backend": info["radio_backend"],
            "precision": precision,
            "power_mode": power_mode,
            "run": r,
            "frames": frames,
            "warmup": warmup,
            "latency_mean_ms": st.mean(lat),
            "latency_std_ms": st.stdev(lat) if len(lat) > 1 else 0.0,
            "latency_median_ms": st.median(lat),
            "latency_p95_ms": float(np.percentile(lat, 95)),
            "latency_p99_ms": float(np.percentile(lat, 99)),
            "pre_mean_ms": _mean(per_frame, "pre_ms"),
            "upload_mean_ms": _mean(per_frame, "upload_ms"),
            "model_mean_ms": st.mean(model),
            "model_p95_ms": float(np.percentile(model, 95)),
            "post_mean_ms": _mean(per_frame, "post_ms"),
            **{f"{k[:-3]}_mean_ms": _mean(per_frame, k) for k in (timer.keys + ["heads_ms"] if timer else [])},
            "fps": frames / total_s,
            "model_fps": 1e3 / st.mean(model),
            "energy_gpu_J_per_frame": gpu_j,
            "energy_cpu_J_per_frame": cpu_j,
            "energy_total_J_per_frame": sum(measured) if measured else math.nan,
            "gpu_peak_mem_MB": torch.cuda.max_memory_allocated(est.device) / 2**20 if clock.cuda else math.nan,
            **{k: v for k, v in e.items() if k not in ("gpu_energy_J", "cpu_energy_J")},
            **{f"info_{k}": v for k, v in info.items()},
        }
        append_row(out_dir / "pose_perf_summary.csv", row)
        rows.append(row)
        ej = "" if math.isnan(row["energy_total_J_per_frame"]) else f", {row['energy_total_J_per_frame'] * 1e3:.1f} mJ/frame"
        print(
            f"  run {r}/{runs}: {row['latency_mean_ms']:.2f} ± {row['latency_std_ms']:.2f} ms end to end "
            f"(pre {row['pre_mean_ms']:.2f}, model {row['model_mean_ms']:.2f}), {row['fps']:.1f} FPS{ej}",
            flush=True,
        )
        if cooldown and r < runs:
            time.sleep(cooldown)
    return rows
