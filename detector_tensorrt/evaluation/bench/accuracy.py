"""Accuracy: run a detector over an evaluation set and score it with pycocotools.

Detections are produced with a low confidence threshold (default 0.001), as required for
a correct mAP, and saved as a COCO results JSON next to the summary.
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import cv2
from pycocotools.cocoeval import COCOeval

from . import RESULTS_DIR
from .datasets import load_eval_set
from .records import append_row, now

# Ultralytics / COCO 80-class index -> official COCO category id
COCO80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27,
    28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80,
    81, 82, 84, 85, 86, 87, 88, 89, 90,
]  # fmt: skip

STAT_NAMES = [
    "mAP50_95", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large",
    "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large",
]  # fmt: skip


def evaluate(detector, dataset: str, tag: str, seqs=None, limit=None, out_dir: Path = RESULTS_DIR) -> dict:
    images, gt, cat_ids = load_eval_set(dataset, seqs, limit)
    keep = set(cat_ids)
    dets = []
    t0 = time.perf_counter()
    for k, im in enumerate(images, 1):
        img = cv2.imread(str(im.path))
        d = detector.predict(img)
        for (x1, y1, x2, y2), score, c in zip(d.xyxy.tolist(), d.conf.tolist(), d.cls.tolist()):
            cat = COCO80_TO_91[c]
            if cat in keep:
                dets.append(
                    {
                        "image_id": im.image_id,
                        "category_id": cat,
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(score, 5),
                    }
                )
        if k % 250 == 0 or k == len(images):
            print(f"  [{dataset}] {k}/{len(images)} images, {len(dets)} detections", flush=True)
    elapsed = time.perf_counter() - t0

    pred_file = out_dir / "accuracy" / f"{tag}__{dataset}.json"
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    pred_file.write_text(json.dumps(dets))

    stats = [0.0] * len(STAT_NAMES)
    log = io.StringIO()
    if dets:
        with contextlib.redirect_stdout(log):
            E = COCOeval(gt, gt.loadRes(dets), "bbox")
            E.params.imgIds = [im.image_id for im in images]
            E.params.catIds = cat_ids
            if dataset != "coco":  # crowded frames: >100 objects per image (VisDrone)
                E.params.maxDets = [1, 10, 300]
            E.evaluate()
            E.accumulate()
            E.summarize()
        stats = [float(s) for s in E.stats]
    print(log.getvalue().split("Accumulating")[-1].split("DONE")[-1].rstrip())

    row = {
        "timestamp": now(),
        "tag": tag,
        "dataset": dataset,
        "sequences": ",".join(seqs) if seqs else "all",
        "n_images": len(images),
        "n_detections": len(dets),
        "conf": getattr(detector, "conf", None),
        "eval_time_s": round(elapsed, 1),
        **{k: round(v, 4) for k, v in zip(STAT_NAMES, stats)},
        **{f"info_{k}": v for k, v in detector.info().items()},
    }
    append_row(out_dir / "accuracy_summary.csv", row)
    return row
