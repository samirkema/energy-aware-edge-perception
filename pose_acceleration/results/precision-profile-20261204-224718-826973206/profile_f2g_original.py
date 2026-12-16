#!/usr/bin/env python3
"""Profile the installed original F2G-Pose, batch 1 FP32, without editing it.

Run from the F2G checkout in its Ubuntu CUDA environment. The default input is
the bundled ROPE teapot. CUDA event ranges measure stream elapsed time, including
launch gaps; they are NOT sums of pure kernel time. CPU/GPU trace is separate.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import functools
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


_ABSENT = object()
COMPONENTS = ("radio", "feature_lifting", "dgcnn", "transformer_excl_moe", "moe", "decoders", "other_model")
COMPONENT_DEFINITIONS = {
    "radio": "base_model.radio_encoder.forward_intermediates, including its normal call overhead",
    "feature_lifting": "RADIO exit to DGCNN entry: spatial feature fusion, pixel-to-point gather, dtype conversion and XYZ concatenation",
    "dgcnn": "base_model.grouper.forward",
    "transformer_excl_moe": "base_model.encoder.forward inclusive time minus its sequential MoeMlp calls",
    "moe": "Sum of all MoeMlp.forward calls inside base_model.encoder (routing, experts and combination)",
    "decoders": "base_model exit to model exit: shape reconstruction/assembly and rotation, translation, size heads",
    "other_model": "Model preamble, point embedding/projection, and decoder preparation; excludes the six named components",
    "transformer_inclusive": "Entire base_model.encoder.forward; contains MoE, do not add it to the exclusive partition",
    "embedding_projection": "DGCNN exit to Transformer entry: positional embedding, input projection and addition",
    "decoder_preparation": "Transformer exit to base_model exit: feature aggregation, global pooling and optional coarse queries/FPS/ranking",
    "model_preamble": "Model entry to RADIO entry",
}


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--checkpoint", type=Path, default=Path("weights/f2g-pose.pt"))
    p.add_argument("--example", type=Path, default=Path("examples/rope"))
    p.add_argument("--radio-repository", type=Path, default=os.getenv("F2G_RADIO_REPOSITORY"))
    p.add_argument("--radio-checkpoint", type=Path, default=os.getenv("F2G_RADIO_CHECKPOINT"))
    p.add_argument("--depth-scale", type=float, default=1.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--warmup", type=positive, default=30)
    p.add_argument("--iterations", type=positive, default=100)
    p.add_argument("--trace-iterations", type=int, default=3, help="0 disables the optional PyTorch trace")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pose-only", action="store_true")
    p.add_argument("--components", action="store_true", help="add RADIO/lifting/DGCNN/Transformer/MoE/decoder CUDA-event ranges")
    p.add_argument("--moe-ab", action="store_true", help="validate and compare original vs dense batched MoE; requires --trace-iterations 0")
    p.add_argument("--radio-moe-ab", action="store_true", help="compare original, MoE-only, RADIO-only and both; requires --trace-iterations 0")
    p.add_argument("--teammate-source", type=Path, help="exported teammate source directory (step 14)")
    p.add_argument("--radio-trt-mode", choices=("fp16", "mixed", "fp32"), default="fp16")
    p.add_argument("--radio-workspace-gb", type=float, default=2.0)
    p.add_argument("--rounds", type=positive, default=4, help="paired rounds for --moe-ab (default: 4)")
    p.add_argument("--output", type=Path, help="new directory; existing directories are never overwritten")
    args = p.parse_args(argv)
    if not args.depth_scale > 0 or args.trace_iterations < 0:
        p.error("depth scale must be positive; trace iterations must be nonnegative")
    if args.moe_ab and (args.components or args.trace_iterations):
        p.error("--moe-ab includes separate component passes; omit --components and set --trace-iterations 0")
    if args.radio_moe_ab:
        if args.moe_ab or args.components or args.trace_iterations:
            p.error("--radio-moe-ab includes component passes; omit --moe-ab/--components and set --trace-iterations 0")
        if not args.teammate_source:
            p.error("--radio-moe-ab requires --teammate-source")
    if not math.isfinite(args.radio_workspace_gb) or args.radio_workspace_gb <= 0:
        p.error("--radio-workspace-gb must be finite and positive")
    return args


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def command(argv):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        return result.stdout.strip() if result.returncode == 0 else "unavailable: " + result.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "unavailable: " + str(exc)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def stats(values):
    return dict(mean_ms=statistics.mean(values), p50_ms=statistics.median(values),
                p95_ms=percentile(values, .95), count=len(values))


def clock_agreement(perf_s, utc_s):
    difference = abs(perf_s - utc_s) / utc_s * 100 if utc_s > 0 else None
    return dict(perf_s=perf_s, utc_s=utc_s, difference_pct=difference,
                status="OK" if difference is not None and difference <= 1 else "REVIEW")


def stage_values(gpu):
    """Require actual upload/model observations instead of reporting false zeros."""
    missing = [name for name in ("model", "upload") if name not in gpu]
    if missing:
        raise RuntimeError("Expected model ranges were not called: " + ", ".join(missing))
    if gpu["model"] <= 0 or gpu["upload"] < 0:
        raise RuntimeError("Invalid CUDA elapsed time")
    return gpu


def component_values(spans, moe_labels):
    """Partition single-stream intervals without counting nested MoE twice.

    Spans are CUDA-event offsets in ms from model entry. Fail on missing calls,
    reordered stages or overlapping/out-of-parent experts instead of inventing
    zero measurements or a misleading percentage breakdown.
    """
    required = ("model", "base_model", "radio", "dgcnn", "transformer_inclusive", *moe_labels)
    missing = [key for key in required if key not in spans]
    if missing:
        raise RuntimeError("Missing component calls: " + ", ".join(missing))
    total = spans["model"][1] - spans["model"][0]
    tolerance = max(1e-4, abs(total) * 1e-6)
    for name in required:
        start, end = spans[name]
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise RuntimeError("Invalid component interval: " + name)
    if total <= 0:
        raise RuntimeError("Invalid model interval")

    def duration(start, end):
        if end < start - tolerance:
            raise RuntimeError("Component order/containment changed; adapt the profiler")
        return max(0.0, end - start)  # Only CUDA float rounding within tolerance.

    model_start, model_end = spans["model"]
    base_start, base_end = spans["base_model"]
    radio_start, radio_end = spans["radio"]
    dgcnn_start, dgcnn_end = spans["dgcnn"]
    transformer_start, transformer_end = spans["transformer_inclusive"]
    ordered = (model_start, base_start, radio_start, radio_end, dgcnn_start,
               dgcnn_end, transformer_start, transformer_end, base_end, model_end)
    for start, end in zip(ordered, ordered[1:]):
        duration(start, end)
    cursor, moe = transformer_start, 0.0
    for start, end in sorted(spans[name] for name in moe_labels):
        duration(cursor, start)
        duration(end, transformer_end)
        moe += end - start
        cursor = end
    transformer = transformer_end - transformer_start
    values = dict(radio=radio_end-radio_start,
                  feature_lifting=duration(radio_end, dgcnn_start),
                  dgcnn=dgcnn_end-dgcnn_start,
                  transformer_excl_moe=duration(moe, transformer), moe=moe,
                  decoders=duration(base_end, model_end),
                  transformer_inclusive=transformer,
                  embedding_projection=duration(dgcnn_end, transformer_start),
                  decoder_preparation=duration(transformer_end, base_end),
                  model_preamble=duration(model_start, radio_start))
    values["other_model"] = sum(values[key] for key in ("embedding_projection", "decoder_preparation", "model_preamble"))
    if abs(sum(values[key] for key in COMPONENTS) - total) > tolerance:
        raise RuntimeError("Component partition does not reconcile with model time")
    return values


class Ranges:
    """Temporary method wrappers. Restore exactly, including on exceptions."""

    def __init__(self, torch):
        self.torch = torch
        self.patches = []
        self.slots = []
        self.gpu = {}
        self.cpu = {}
        self.trace = False

    def begin(self):
        self.cpu = {}
        self.gpu = {}
        for slot in self.slots:
            slot[3] = False

    def wrap(self, obj, method, label, gpu=True):
        original = getattr(obj, method)
        previous = vars(obj).get(method, _ABSENT)
        slot = [label, None, None, False]
        if gpu:
            slot[1] = self.torch.cuda.Event(enable_timing=True)
            slot[2] = self.torch.cuda.Event(enable_timing=True)
        self.slots.append(slot)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            if slot[3]:
                raise RuntimeError(f"Range {label} called twice in one prediction; profiler needs adapting")
            slot[3] = True
            scope = self.torch.profiler.record_function("f2g/" + label) if self.trace else nullcontext()
            with scope:
                if gpu:
                    slot[1].record()
                start = time.perf_counter_ns()
                try:
                    return original(*args, **kwargs)
                finally:
                    self.cpu[label] = self.cpu.get(label, 0.0) + (time.perf_counter_ns() - start) / 1e6
                    if gpu:
                        slot[2].record()

        setattr(obj, method, measured)
        self.patches.append((obj, method, previous))

    def collect(self):
        # Caller has synchronized the prediction once; no per-stage barriers.
        for label, start, end, called in self.slots:
            if called and start is not None:
                self.gpu[label] = self.gpu.get(label, 0.0) + start.elapsed_time(end)
        return stage_values(self.gpu)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for obj, method, previous in reversed(self.patches):
            if previous is _ABSENT:
                delattr(obj, method)
            else:
                setattr(obj, method, previous)
        self.patches.clear()
        self.slots.clear()


class ComponentRanges(Ranges):
    """Reuse original methods and event endpoints, without editing model source."""

    def __init__(self, torch):
        super().__init__(torch)
        self.moe_labels = []
        self.stream = torch.cuda.current_stream()

    def wrap(self, obj, method, label, gpu=True):
        # The partition assumes these entries/exits use a single CUDA stream.
        original = getattr(obj, method)
        @functools.wraps(original)
        def same_stream(*args, **kwargs):
            if gpu and self.torch.cuda.current_stream() != self.stream:
                raise RuntimeError("Component profiler requires the original single-stream execution")
            result = original(*args, **kwargs)
            if gpu and self.torch.cuda.current_stream() != self.stream:
                raise RuntimeError("CUDA stream changed inside a component")
            return result
        previous = vars(obj).get(method, _ABSENT)
        setattr(obj, method, same_stream)
        self.patches.append((obj, method, previous))
        super().wrap(obj, method, label, gpu=gpu)

    def collect(self):
        super().collect()
        slots = {label: (start, end) for label, start, end, called in self.slots if called and start is not None}
        origin = slots["model"][0]
        names = ("model", "base_model", "radio", "dgcnn", "transformer_inclusive", *self.moe_labels)
        spans = {name: (0.0 if slots[name][0] is origin else origin.elapsed_time(slots[name][0]),
                        origin.elapsed_time(slots[name][1])) for name in names if name in slots}
        self.gpu.update(component_values(spans, self.moe_labels))
        return self.gpu


def install_ranges(ranges, estimator):
    from f2g_pose.preprocess import Observation
    ranges.wrap(estimator, "preprocess", "preprocess", gpu=False)
    ranges.wrap(Observation, "tensors", "upload", gpu=True)
    ranges.wrap(estimator, "decode", "decode", gpu=False)
    ranges.wrap(estimator.model, "forward", "model")
    if isinstance(ranges, ComponentRanges):
        from f2g_pose.transformer import MoeMlp
        base = estimator.model.base_model
        if type(base.grouper).__name__ != "DGCNN_Grouper":
            raise RuntimeError("This checkpoint does not use DGCNN; adapt component labels before profiling")
        ranges.wrap(base, "forward", "base_model")
        ranges.wrap(base.radio_encoder, "forward_intermediates", "radio")
        ranges.wrap(base.grouper, "forward", "dgcnn")
        ranges.wrap(base.encoder, "forward", "transformer_inclusive")
        for name, module in base.encoder.named_modules():
            if isinstance(module, MoeMlp):
                label = "moe_" + name.replace(".", "_")
                ranges.moe_labels.append(label)
                ranges.wrap(module, "forward", label)


def run_pass(predict, torch, count, output, name, ranges=None):
    rows = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    utc_start, perf_start = time.time(), time.perf_counter()
    for index in range(count):
        if ranges:
            ranges.begin()
        start = time.perf_counter_ns()
        prediction = predict()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        row = dict(iteration=index, end_to_end_wall_ms=elapsed)
        if ranges:
            gpu = ranges.collect()
            row.update({key + "_cuda_ms": value for key, value in gpu.items()})
            row.update({key + "_host_ms": value for key, value in ranges.cpu.items()})
        rows.append(row)
        del prediction
    perf_s, utc_s = time.perf_counter() - perf_start, time.time() - utc_start
    write_csv(output / (name + ".csv"), rows)
    report = dict(latency=stats([row["end_to_end_wall_ms"] for row in rows]),
                  clocks=clock_agreement(perf_s, utc_s),
                  peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20)
    print(f"{name}: {report['latency']['mean_ms']:.3f} ms/object; clock check {report['clocks']['status']}", flush=True)
    return rows, report


def main(argv=None):
    args = arguments(argv)
    root = args.root.expanduser().resolve()
    def resolve(path):
        path = path.expanduser()
        return (path if path.is_absolute() else root / path).resolve()
    checkpoint, example = resolve(args.checkpoint), resolve(args.example)
    radio_repo = resolve(args.radio_repository or Path("third_party_local/RADIO"))
    radio_checkpoint = resolve(args.radio_checkpoint or Path("weights/radio-v2.5-l_half.pth.tar"))
    files = [checkpoint, radio_checkpoint, *(example / name for name in ("rgb.png", "depth.npy", "mask.png", "K.txt"))]
    missing = [str(path) for path in files if not path.is_file()]
    if not (radio_repo / "hubconf.py").is_file():
        missing.append(str(radio_repo / "hubconf.py"))
    if missing:
        raise SystemExit("Missing prerequisites (f2g_command.md steps 7-9):\n" + "\n".join(missing))

    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    import numpy as np
    import torch
    import f2g_pose
    from f2g_pose.estimator import PoseEstimator
    from f2g_pose.io import load_inputs, save_prediction
    source = Path(f2g_pose.__file__).resolve()
    if not source.is_relative_to(root / "src"):
        raise SystemExit(f"Wrong F2G import: {source}; activate {root / '.venv/bin/activate'}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("Run in the Ubuntu F2G CUDA environment; CUDA is required.")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    prefix = ("radio-moe-ab-" if args.radio_moe_ab else "moe-ab-" if args.moe_ab
              else "profile-components-" if args.components else "profile-original-")
    output = resolve(args.output) if args.output else root / "outputs" / (prefix + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}\nRecording versions and checkpoint hashes...", flush=True)
    meta = dict(created_utc=datetime.now(timezone.utc).isoformat(), python=sys.version, executable=sys.executable,
                platform=platform.platform(), gpu=torch.cuda.get_device_name(device),
                capability=torch.cuda.get_device_capability(device), torch=torch.__version__, cuda=torch.version.cuda,
                f2g_source=str(source), f2g_commit=command(["git", "-C", str(root), "rev-parse", "HEAD"]),
                radio_commit=command(["git", "-C", str(radio_repo), "rev-parse", "HEAD"]),
                precision=(f"four-way comparison: RADIO TensorRT {args.radio_trt_mode} only in radio/both; "
                           "all other operations FP32; autocast off; PyTorch/TensorRT TF32 off"
                           if args.radio_moe_ab else "fp32; autocast off; matmul and cuDNN TF32 off"), batch_size=1,
                mode="pose-only" if args.pose_only else "pose+shape", arguments=vars(args),
                input_hashes={str(path): digest(path) for path in files},
                script_sha256=digest(Path(__file__)),
                dependencies=sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()),
                gpu_status=command(["nvidia-smi"]),
                scope="Repeated single preloaded RGB-D object, includes preprocessing/upload/model/decode; excludes disk IO, mask generation and output saving.")
    (output / "source.diff").write_text(command(["git", "-C", str(root), "diff", "HEAD", "--", "src", "pyproject.toml"]), encoding="utf-8")
    write_json(output / "metadata.json", meta)
    if args.radio_moe_ab:
        from f2g_radio_trt import preflight
        preflight(args.teammate_source)
    print("Loading original F2G-Pose...", flush=True)
    estimator = PoseEstimator(checkpoint, radio_repository=radio_repo, radio_checkpoint=radio_checkpoint,
                              device=str(device), seed=args.seed)
    meta["model_config"] = estimator.config
    if args.components:
        from f2g_pose.transformer import MoeMlp
        meta["component_definitions"] = COMPONENT_DEFINITIONS
        meta["moe_modules"] = [{"path": "base_model.encoder." + name,
                                "timer": "moe_" + name.replace(".", "_"),
                                "experts": module.num_experts, "top_k": module.top_k}
                               for name, module in estimator.model.base_model.encoder.named_modules()
                               if isinstance(module, MoeMlp)]
    write_json(output / "metadata.json", meta)
    rgb, depth, intrinsics, mask = load_inputs(example / "rgb.png", example / "depth.npy", example / "mask.png", example / "K.txt")
    def predict():
        return estimator.predict(rgb, depth, intrinsics, mask, args.depth_scale, return_shape=not args.pose_only)

    reference = predict()
    save_prediction(reference, output / "prediction")
    if args.radio_moe_ab:
        from benchmark_f2g_radio_moe import compare
        compare(estimator, predict, args, output, torch, np)
        return
    if args.moe_ab:
        from benchmark_f2g_moe import compare
        compare(estimator, predict, args, output, torch, np)
        return
    print(f"Real inference passed. Warming up {args.warmup} times...", flush=True)
    for _ in range(args.warmup):
        predict()
    _, before = run_pass(predict, torch, args.iterations, output, "baseline_before")
    range_class = ComponentRanges if args.components else Ranges
    with range_class(torch) as ranges:
        install_ranges(ranges, estimator)
        # Initialize CUDA event objects and verify wrappers preserve the prediction.
        for _ in range(5):
            ranges.begin()
            checked = predict()
            torch.cuda.synchronize()
            ranges.collect()
        for key in ("rotation", "translation_m", "size_m", "points_cam_m"):
            if key in reference:
                np.testing.assert_allclose(checked[key], reference[key], rtol=1e-5, atol=1e-6,
                                           err_msg=f"Instrumentation changed {key}")
        stage_rows, instrumented = run_pass(predict, torch, args.iterations, output, "stages", ranges)
    _, after = run_pass(predict, torch, args.iterations, output, "baseline_after")

    model_mean = statistics.mean(row["model_cuda_ms"] for row in stage_rows)
    if model_mean <= 0:
        raise RuntimeError("Invalid model CUDA timing")
    stage_summary = [dict(stage=name, timer=timer, **stats([row[name + "_" + timer + "_ms"] for row in stage_rows]))
                     for name, timer in (("preprocess", "host"), ("upload", "host"), ("upload", "cuda"),
                                         ("model", "host"), ("model", "cuda"), ("decode", "host"))]
    baseline_mean = (before["latency"]["mean_ms"] + after["latency"]["mean_ms"]) / 2
    overhead_pct = 100 * (instrumented["latency"]["mean_ms"] / baseline_mean - 1)
    drift_pct = 100 * (after["latency"]["mean_ms"] / before["latency"]["mean_ms"] - 1)
    report = dict(baseline_before=before, instrumented=instrumented, baseline_after=after,
                  model_cuda_mean_ms=model_mean, stages=stage_summary,
                  instrumentation_difference_pct=overhead_pct, baseline_drift_pct=drift_pct,
                  notes=["CUDA times are stream elapsed, not pure kernel execution time.",
                         "Host and CUDA times overlap; do not add them together.",
                         "Decode host time includes waiting for preceding GPU work; do not sum it with model CUDA time.",
                         "Repeated one-object profile is diagnostic, not dataset accuracy or independent statistical repeats.",
                         "Clock agreement alone does not prove absolute timing accuracy."])
    if args.components:
        report["components"] = [dict(stage=name, timer="cuda", definition=COMPONENT_DEFINITIONS[name],
                                     **stats([row[name + "_cuda_ms"] for row in stage_rows]),
                                     model_share_pct=100 * statistics.mean(row[name + "_cuda_ms"] for row in stage_rows) / model_mean)
                                for name in COMPONENTS]
        detail_names = ("transformer_inclusive", "embedding_projection", "decoder_preparation", "model_preamble",
                        *(entry["timer"] for entry in meta["moe_modules"]))
        report["component_details"] = [dict(stage=name, timer="cuda", **stats([row[name + "_cuda_ms"] for row in stage_rows]))
                                       for name in detail_names]
        report["moe_module_count"] = len(meta["moe_modules"])
        report["notes"].append("The component partition excludes nested MoE from Transformer. Inclusive Transformer and detail rows must not be added again.")
        report["notes"].append("Other model time contains embedding/projection, decoder preparation and model preamble. Decoders means heads/shape reconstruction after base_model.")
    write_json(output / "summary.json", report)
    lines = ["Original F2G-Pose: batch 1 FP32, " + meta["mode"],
             f"Model CUDA-stream mean: {model_mean:.3f} ms", "", "Stage / timer                 mean ms     p50 ms     p95 ms"]
    for row in stage_summary:
        label = row["stage"] + " / " + row["timer"]
        lines.append(f"{label:<28} {row['mean_ms']:8.3f} {row['p50_ms']:10.3f} {row['p95_ms']:10.3f}")
    if args.components:
        lines += ["", "Model components (CUDA stream): mean ms     p50 ms     p95 ms    model %"]
        for row in report["components"]:
            lines.append(f"{row['stage']:<28} {row['mean_ms']:8.3f} {row['p50_ms']:10.3f} {row['p95_ms']:10.3f} {row['model_share_pct']:9.2f}")
        lines += ["", "Nested/preparation details (already counted above):"]
        for row in report["component_details"]:
            lines.append(f"{row['stage']:<34} {row['mean_ms']:8.3f} ms mean")
        lines += [f"MoE modules called per prediction: {report['moe_module_count']}.",
                  "Transformer excludes MoE in the partition; inclusive Transformer is a separate detail.",
                  "Decoders = heads/shape reconstruction. Other = embeddings, decoder preparation, model preamble."]
    lines += ["", f"Instrumentation difference: {overhead_pct:+.1f}%; baseline before/after drift: {drift_pct:+.1f}%.",
              "Host/CUDA timings overlap. Decode includes GPU waiting; do not sum with model CUDA time.",
              "Baseline wall means: before %.3f ms, after %.3f ms (includes CPU prep and decoding)." %
              (before["latency"]["mean_ms"], after["latency"]["mean_ms"]),
              "Baseline peak PyTorch allocated memory: %.1f MiB; reserved: %.1f MiB." %
              (max(before["peak_allocated_MiB"], after["peak_allocated_MiB"]),
               max(before["peak_reserved_MiB"], after["peak_reserved_MiB"]))]
    if abs(overhead_pct) > 10 or abs(drift_pct) > 10:
        lines.append("REVIEW: >10% instrumentation difference or baseline drift; stage timings are provisional.")
    if any(item["clocks"]["status"] != "OK" for item in (before, instrumented, after)):
        lines.append("REVIEW: host clocks disagree; investigate before presenting absolute wall latency.")
    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)

    trace_status = {"status": "disabled"}
    if args.trace_iterations:
        print(f"Capturing {args.trace_iterations} separate diagnostic trace iterations...", flush=True)
        try:
            with range_class(torch) as ranges:
                install_ranges(ranges, estimator)
                ranges.trace = True
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA],
                                            record_shapes=False, profile_memory=False, with_stack=False) as prof:
                    for _ in range(args.trace_iterations):
                        ranges.begin()
                        predict()
                        torch.cuda.synchronize()
                        prof.step()
            prof.export_chrome_trace(str(output / "trace.json"))
            (output / "operators.txt").write_text(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40), encoding="utf-8")
            cuda_events = sum(str(event.device_type).endswith("CUDA") for event in prof.events())
            trace_status = dict(status="OK" if cuda_events else "REVIEW: CUDA kernel activities missing", cuda_events=cuda_events)
        except Exception as exc:
            trace_status = dict(status="FAILED; CUDA-event stage measurements saved separately", error=repr(exc))
        write_json(output / "trace_status.json", trace_status)
    report["trace"] = trace_status
    write_json(output / "summary.json", report)
    print(f"\nSaved: {output}\nRead summary.txt first. Trace: {trace_status['status']}", flush=True)


if __name__ == "__main__":
    main()
