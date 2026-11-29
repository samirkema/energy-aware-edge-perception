#!/usr/bin/env python3
"""Evaluation workflow CLI.

    python3 evaluation/run.py info
    python3 evaluation/run.py accuracy --weights models/weights/yolo26n.pt --dataset coco
    python3 evaluation/run.py perf     --weights models/weights/yolo26n.pt --dataset visdrone
    python3 evaluation/run.py stream   --weights models/weights/yolo26n.pt --dataset visdrone --pipeline threaded --fps 30 0
    python3 evaluation/run.py report   --baseline yolo26n-pytorch-fp32-640

    python3 evaluation/run.py pose-accuracy   # F2G-Pose, after scripts/install_f2g.sh (NVIDIA only)
    python3 evaluation/run.py pose-perf --both-modes
    python3 evaluation/run.py pose-radio-check    # RADIO TensorRT precision modes vs PyTorch

See evaluation/README.md for the full protocol.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench import RESULTS_DIR, datasets  # noqa: E402


def detector_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--weights", required=True, help="model file (.pt, .onnx, .engine, .mlpackage)")
    p.add_argument("--detector", help="custom pipeline 'module:Class' (default: Ultralytics)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", help="cuda:0 | mps | cpu (default: best available)")
    p.add_argument("--half", action="store_true", help="FP16 inference (PyTorch/ONNX backends)")
    p.add_argument("--nms-free", action="store_true", help="YOLO26: use the one-to-one head, no NMS")
    p.add_argument("--precision", help="label stored in results: fp32 | fp16 | int8 (default: from --half)")
    p.add_argument("--tag", help="configuration name (default: <model>-<backend>-<precision>-<imgsz>)")
    p.add_argument("--dataset", choices=datasets.DATASETS, default="coco")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)


def detector_kwargs(args, conf: float) -> dict:
    return dict(weights=args.weights, imgsz=args.imgsz, device=args.device, half=args.half, conf=conf, nms_free=args.nms_free)


def make_tag(args) -> str:
    from bench.detectors import backend_of

    precision = args.precision or ("fp16" if args.half else "fp32")
    return args.tag or f"{Path(args.weights).name.split('.')[0]}-{backend_of(args.weights)}-{precision}-{args.imgsz}{'-e2e' if args.nms_free else ''}"


def build(args, conf: float):
    from bench.detectors import load_detector

    return load_detector(args.detector, **detector_kwargs(args, conf)), make_tag(args)


def cmd_info(_):
    import torch

    from bench.detectors import default_device
    from bench.energy import EnergySession
    from bench.records import system_info

    dev = default_device()
    for k, v in system_info().items():
        print(f"{k:12s} {v}")
    print(f"{'device':12s} {dev}")
    print(f"{'energy':12s} {EnergySession(dev).sources}")
    print(f"{'mps':12s} {torch.backends.mps.is_available()}")
    for ds in datasets.DATASETS:
        try:
            seqs = datasets.sequences(ds)
            n = sum(len(datasets.frame_paths(ds, s)) for s in seqs)
            print(f"{'data/' + ds:12s} {len(seqs)} sequence(s), {n} frames")
        except FileNotFoundError as e:
            print(f"{'data/' + ds:12s} MISSING ({e})")


def cmd_accuracy(args):
    from bench.accuracy import evaluate

    det, tag = build(args, conf=args.conf)
    print(f"[accuracy] {tag} on {args.dataset}")
    r = evaluate(det, args.dataset, tag, seqs=args.seq, limit=args.limit, out_dir=args.out)
    print(f"[accuracy] mAP@0.5:0.95 = {r['mAP50_95']:.4f}   mAP@0.5 = {r['mAP50']:.4f}")


def cmd_perf(args):
    from bench.perf import run

    det, tag = build(args, conf=args.conf)
    seqs = args.seq or [None]
    for seq in seqs:
        run(
            det,
            args.dataset,
            tag,
            seq=seq,
            frames=args.frames,
            warmup=args.warmup,
            runs=args.runs,
            preload=args.preload,
            cooldown=args.cooldown,
            power_mode=args.power_mode,
            out_dir=args.out,
        )


def cmd_stream(args):
    from bench.stream import run_stream
    from bench.streaming import load_stream

    tag = make_tag(args)
    for seq in args.seq or [None]:
        for fps in args.fps:
            kw = detector_kwargs(args, args.conf)
            if args.pipeline == "threaded":
                kw["depth"] = args.depth
            sdet = load_stream(args.pipeline, args.detector, **kw)
            run_stream(
                sdet,
                args.dataset,
                tag,
                seq=seq,
                frames=args.frames,
                warmup=args.warmup,
                runs=args.runs,
                preload=args.preload,
                fps=fps,
                max_inflight=args.max_inflight,
                cooldown=args.cooldown,
                power_mode=args.power_mode,
                out_dir=args.out,
            )


def _pose_env():
    # Published F2G-Pose evaluation: no TF32 in cuBLAS. Must be set before torch loads.
    os.environ.setdefault("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0")


def cmd_pose_accuracy(args):
    _pose_env()
    from bench import pose

    tag = pose.make_tag(args.precision, tag=args.tag, radio=args.radio_backend, trt_mode=args.radio_trt_mode)
    print(f"[pose-accuracy] {tag} on {args.split} ({args.protocol} protocol)")
    r = pose.evaluate(
        args.checkpoint, tag, split=args.split, protocol=args.protocol, data_root=args.data_root,
        object_meta=args.object_meta, manifest=args.manifest, precision=args.precision,
        batch_size=args.batch_size, limit=args.limit, workers=args.workers, metric_workers=args.metric_workers,
        radio_repository=args.radio_repository, radio_checkpoint=args.radio_checkpoint,
        device=args.device, seed=args.seed, radio_backend=args.radio_backend, radio_trt_mode=args.radio_trt_mode,
        radio_min_cosine=args.radio_min_cosine, out_dir=args.out,
    )
    print(
        f"[pose-accuracy] {r['samples']} objects: AUC25 {r['AUC25']:.2f}  AUC50 {r['AUC50']:.2f}  AUC75 {r['AUC75']:.2f}  "
        f"rotation {r['rotation_err_deg']:.2f}°  translation {r['translation_err_cm']:.3f} cm"
    )


def cmd_pose_perf(args):
    _pose_env()
    from bench import pose

    data_root, _, manifest = pose.resolve_data(args.split, args.data_root, None, args.manifest)
    samples = pose.preload_samples(args.split, data_root, manifest, args.preload, args.seed)
    est = pose.load_estimator(args.checkpoint, args.radio_repository, args.radio_checkpoint, args.device, args.seed)
    if args.radio_backend == "tensorrt":
        pose.use_radio_tensorrt(est, samples, mode=args.radio_trt_mode, min_cosine=args.radio_min_cosine)
    elif args.radio_backend == "pytorch-fp16":
        pose.use_radio_fp16(est, samples, min_cosine=args.radio_min_cosine)
    if args.prep == "gpu":
        from bench.pose_prep import check_equivalence

        c = check_equivalence(samples, est.device, image_size=est.config.get("image_size", 336))
        print(f"[pose-perf] GPU pre-processing vs original: {c['same_points_selected']}/{c['cases']} identical point selections, max diff {c['max_abs_diff_m']:.2e} m")
    for pose_only in ([False, True] if args.both_modes else [args.pose_only]):
        tag = pose.make_tag(args.precision, pose_only, args.tag, args.prep, args.radio_backend, args.radio_trt_mode)
        if args.tag and args.both_modes and pose_only:
            tag += "-poseonly"
        print(f"[pose-perf] {tag} on {args.split}")
        pose.run_perf(
            est, samples, tag, args.split, frames=args.frames, warmup=args.warmup, runs=args.runs,
            precision=args.precision, pose_only=pose_only, prep=args.prep, stages=not args.no_stages, cooldown=args.cooldown,
            power_mode=args.power_mode, out_dir=args.out,
        )


def cmd_pose_radio_check(args):
    _pose_env()
    import json
    import math

    from bench import pose
    from bench.pose_trt import MIN_COSINE, diagnose, worst_cosine

    data_root, _, manifest = pose.resolve_data(args.split, args.data_root, None, args.manifest)
    samples = pose.preload_samples(args.split, data_root, manifest, args.objects, args.seed)
    est = pose.load_estimator(args.checkpoint, args.radio_repository, args.radio_checkpoint, args.device, args.seed)
    obs = pose.check_observations(samples, est.config.get("image_size", 336), n=args.objects)
    rows = diagnose(est, obs, modes=args.modes)
    print(f"\n[pose-radio-check] RADIO features vs PyTorch FP32 on {len(obs)} objects (batch 1)")
    print(f"{'variant':24s} {'ms':>7s} {'min cosine':>11s} " + " ".join(f"{o + ' rel.err':>16s}" for o in ("layer8", "layer16", "layer23")) + "  verdict")
    for r in rows:
        c = r.get("check")
        if r.get("error"):
            print(f"{r['variant']:24s} {'—':>7s}  build/run failed: {r['error']}")
            continue
        if c is None:
            print(f"{r['variant']:24s} {r['ms']:7.2f} {'(reference)':>11s}")
            continue
        w = worst_cosine(c)
        ok = w >= MIN_COSINE and all(v["finite"] for v in c.values())
        r["verdict"] = "ok" if ok else "WRONG"
        print(f"{r['variant']:24s} {r['ms']:7.2f} {w:11.5f} " + " ".join(f"{v['rel_err']:16.2%}" for v in c.values())
              + f"  {r['verdict']}" + ("" if all(v["finite"] for v in c.values()) else " (inf/NaN)"))
    print(f"\nref. max |feature| per layer: " + ", ".join(f"{k} {v['ref_max_abs']:.0f}" for k, v in (rows[1]["check"] or {}).items()))
    out = args.out / "pose" / "radio_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"objects": len(obs), "min_cosine": MIN_COSINE, "rows": rows}, indent=1,
                              default=lambda x: None if isinstance(x, float) and math.isnan(x) else str(x)))
    print(f"[pose-radio-check] -> {out}")


def pose_args(p: argparse.ArgumentParser) -> None:
    f2g = Path(__file__).resolve().parents[1] / "models" / "F2G-Pose"
    p.add_argument("--checkpoint", default=str(f2g / "weights" / "f2g-pose.pt"), help="F2G-Pose weights (default: models/F2G-Pose/weights/f2g-pose.pt)")
    p.add_argument("--radio-repository", help="RADIO source (default: $F2G_RADIO_REPOSITORY, else models/F2G-Pose/third_party_local/RADIO)")
    p.add_argument("--radio-checkpoint", help="RADIO weights (default: $F2G_RADIO_CHECKPOINT, else models/F2G-Pose/weights/radio-v2.5-l_half.pth.tar)")
    p.add_argument("--split", choices=("rope", "sope"), default="rope")
    p.add_argument("--data-root", help="Omni6DPose ROPE/ or SOPE/ folder (default: the bundled ROPE sample)")
    p.add_argument("--manifest", help="JSONL list of objects to use (F2G-Pose format)")
    p.add_argument("--precision", choices=("fp32", "bf16", "fp16"), help="autocast precision")
    p.add_argument("--tag", help="configuration name (default: f2g-pose-pytorch-<precision>[-poseonly])")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--radio-backend", choices=("pytorch", "pytorch-fp16", "tensorrt"), default="pytorch",
                   help="RADIO backbone: PyTorch FP32 (published setting), PyTorch under FP16 autocast (-radiofp16), "
                        "or a TensorRT engine (-radiotrt-<mode>)")
    p.add_argument("--radio-trt-mode", choices=("mixed", "fp16", "fp32"), default="mixed",
                   help="TensorRT precision: mixed = FP16 with normalisation / softmax / reductions in FP32 (default); "
                        "fp16 = all FP16 (fast but wrong features on RADIO: AUC50 29.6 -> 18.4 on a T4); fp32")
    p.add_argument("--radio-min-cosine", type=float, default=None,
                   help="stop if TensorRT vs PyTorch RADIO features have a lower cosine similarity (default 0.99; 0 = never stop)")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)


def cmd_report(args):
    from bench.report import build as build_report

    path = build_report(args.baseline, args.accuracy_dataset, args.out)
    print(f"[report] {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="hardware, energy meters and datasets found").set_defaults(fn=cmd_info)

    a = sub.add_parser("accuracy", help="mAP with pycocotools")
    detector_args(a)
    a.add_argument("--seq", nargs="+", help="VisDrone/MOT17 sequences (default: all with ground truth)")
    a.add_argument("--limit", type=int, help="max images (COCO) or frames per sequence (video)")
    a.add_argument("--conf", type=float, default=0.001, help="confidence threshold (keep low for mAP)")
    a.set_defaults(fn=cmd_accuracy)

    p = sub.add_parser("perf", help="latency / FPS / energy, repeated runs")
    detector_args(p)
    p.add_argument("--seq", nargs="+", help="sequence(s) to stream (default: first one)")
    p.add_argument("--frames", type=int, default=1000, help="timed frames per run")
    p.add_argument("--warmup", type=int, default=100, help="discarded frames per run")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--preload", type=int, default=300, help="frames decoded into RAM, then cycled")
    p.add_argument("--cooldown", type=float, default=0.0, help="seconds of pause between runs")
    p.add_argument("--conf", type=float, default=0.25, help="deployment confidence threshold")
    p.add_argument("--power-mode", default="default", help="label: AC, battery, cap-60W, ...")
    p.set_defaults(fn=cmd_perf)

    s = sub.add_parser("stream", help="camera-like stream, pipelines that overlap frames")
    detector_args(s)
    s.add_argument("--pipeline", default="sequential", help="sequential | threaded | module:Class (StreamingDetector)")
    s.add_argument("--fps", type=float, nargs="+", default=[30.0], help="camera frame rate(s); 0 = push as fast as possible")
    s.add_argument("--max-inflight", type=int, default=4, help="frames allowed inside the pipeline at once")
    s.add_argument("--depth", type=int, default=2, help="queue size between stages (threaded pipeline)")
    s.add_argument("--seq", nargs="+", help="sequence(s) to stream (default: first one)")
    s.add_argument("--frames", type=int, default=1000, help="frames offered per run")
    s.add_argument("--warmup", type=int, default=100)
    s.add_argument("--runs", type=int, default=10)
    s.add_argument("--preload", type=int, default=300)
    s.add_argument("--cooldown", type=float, default=0.0)
    s.add_argument("--conf", type=float, default=0.25)
    s.add_argument("--power-mode", default="default")
    s.set_defaults(fn=cmd_stream)

    pa = sub.add_parser("pose-accuracy", help="F2G-Pose: AUC / VUS / pose errors with its own evaluator")
    pose_args(pa)
    pa.add_argument("--protocol", choices=("full", "historical"), default="full")
    pa.add_argument("--object-meta", help="real_obj_meta.json / obj_meta.json (default: <data-root>/../Meta)")
    pa.add_argument("--limit", type=int, help="max objects (quick test)")
    pa.add_argument("--batch-size", type=int, default=32)
    pa.add_argument("--workers", type=int, default=4, help="data-loader workers")
    pa.add_argument("--metric-workers", type=int, default=4)
    pa.set_defaults(fn=cmd_pose_accuracy, default_precision="bf16")

    pp = sub.add_parser("pose-perf", help="F2G-Pose: latency / FPS / energy, repeated runs")
    pose_args(pp)
    pp.add_argument("--pose-only", action="store_true", help="skip shape completion")
    pp.add_argument("--both-modes", action="store_true", help="measure pose+shape, then pose-only")
    pp.add_argument("--prep", choices=("cpu", "gpu"), default="cpu", help="pre-processing: original (cpu) or outlier filter on the GPU (gpu)")
    pp.add_argument("--no-stages", action="store_true", help="do not time RADIO / DGCNN / transformer / heads separately")
    pp.add_argument("--frames", type=int, default=500, help="timed objects per run")
    pp.add_argument("--warmup", type=int, default=30, help="discarded objects per run")
    pp.add_argument("--runs", type=int, default=10)
    pp.add_argument("--preload", type=int, default=50, help="objects loaded into RAM, then cycled")
    pp.add_argument("--cooldown", type=float, default=0.0)
    pp.add_argument("--power-mode", default="default")
    pp.set_defaults(fn=cmd_pose_perf, default_precision="fp32")

    rc = sub.add_parser("pose-radio-check", help="F2G-Pose: RADIO features of each TensorRT precision mode vs PyTorch (a few minutes)")
    pose_args(rc)
    rc.add_argument("--modes", nargs="+", choices=("mixed", "fp16", "fp32"), default=["mixed", "fp16", "fp32"])
    rc.add_argument("--objects", type=int, default=16, help="objects compared")
    rc.set_defaults(fn=cmd_pose_radio_check, default_precision="fp32")

    r = sub.add_parser("report", help="statistics, comparison and figures")
    r.add_argument("--baseline", help="tag used as reference for speed-up / energy reduction")
    r.add_argument("--accuracy-dataset", default="coco", help="mAP used on the Pareto plot")
    r.add_argument("--out", type=Path, default=RESULTS_DIR)
    r.set_defaults(fn=cmd_report)

    args = ap.parse_args()
    if getattr(args, "default_precision", None) and args.precision is None:
        args.precision = args.default_precision  # bf16 for accuracy (published protocol), fp32 for speed
    args.fn(args)


if __name__ == "__main__":
    main()
