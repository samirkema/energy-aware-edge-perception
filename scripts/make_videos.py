#!/usr/bin/env python3
"""Turn the video datasets (stored as one JPEG per frame) back into .mp4 videos.

VisDrone2019-VID and MOT17 are videos, distributed as image sequences. This rebuilds one
.mp4 per sequence, at its native resolution and frame rate, so a detector can be run on
a real video stream and watched live, e.g.:

    yolo predict model=models/weights/yolo26n.pt source=data/videos/visdrone/uav0000086_00000_v.mp4 show=True

Frame rates: MOT17 from each sequence's seqinfo.ini (14, 25 or 30 fps); VisDrone-VID does not
publish one, 30 fps is used (--visdrone-fps).

    python3 scripts/make_videos.py                       # all sequences -> data/videos/
    python3 scripts/make_videos.py --datasets visdrone --max-width 1920
"""

from __future__ import annotations

import argparse
import configparser
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def sequences(dataset: str, visdrone_fps: float):
    """(name, frame paths, fps) for each sequence found locally."""
    if dataset == "visdrone":
        for d in sorted((DATA / "visdrone_vid/VisDrone2019-VID-val/sequences").glob("*")):
            if d.is_dir():
                yield d.name, sorted(d.glob("*.jpg")), visdrone_fps
    elif dataset == "mot17":
        for d in sorted((DATA / "mot17/MOT17").glob("*/*")):
            ini = d / "seqinfo.ini"
            if ini.is_file():
                c = configparser.ConfigParser()
                c.read(ini)
                s = c["Sequence"]
                yield f"{d.parent.name}_{d.name}", sorted((d / s.get("imDir", "img1")).glob(f"*{s.get('imExt', '.jpg')}")), float(s["frameRate"])


def writer(path: Path, fps: float, size: tuple[int, int]):
    """H.264 if this OpenCV build can write it (plays everywhere), else MPEG-4 Part 2."""
    for codec in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if w.isOpened():
            return w, codec
    raise RuntimeError(f"OpenCV cannot write {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=("visdrone", "mot17"), default=["visdrone", "mot17"])
    ap.add_argument("--out", type=Path, default=DATA / "videos")
    ap.add_argument("--visdrone-fps", type=float, default=30.0)
    ap.add_argument("--max-width", type=int, help="downscale wider frames (keeps the aspect ratio), e.g. 1920")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    made = 0
    for ds in args.datasets:
        seqs = list(sequences(ds, args.visdrone_fps))
        if not seqs:
            print(f"[{ds}] no sequence found in data/ (run scripts/download_data.sh {ds})")
            continue
        (args.out / ds).mkdir(parents=True, exist_ok=True)
        for name, frames, fps in seqs:
            out = args.out / ds / f"{name}.mp4"
            if out.exists() and not args.overwrite:
                print(f"[{ds}] {out.name}: exists, skipped")
                continue
            first = cv2.imread(str(frames[0]))
            h, w = first.shape[:2]
            resize = bool(args.max_width and w > args.max_width)
            if resize:
                h, w = round(h * args.max_width / w / 2) * 2, args.max_width
            h, w = h - h % 2, w - w % 2  # H.264 needs even sizes: crop the last odd row / column (e.g. 1904x1071)
            vw, codec = writer(out, fps, (w, h))
            for f in frames:
                img = cv2.imread(str(f))
                if resize:
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                img = img[:h, :w]
                vw.write(img)
            vw.release()
            print(f"[{ds}] {out.name}: {len(frames)} frames, {w}x{h}, {fps:g} fps, {codec}, {len(frames) / fps:.0f} s, {out.stat().st_size / 1e6:.0f} MB", flush=True)
            made += 1
    print(f"{made} video(s) written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
