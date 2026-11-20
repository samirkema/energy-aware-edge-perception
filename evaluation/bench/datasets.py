"""Frame sources and ground truth for COCO val2017, VisDrone2019-VID and MOT17.

Every dataset is exposed the same way:
  * frame_paths(dataset, seq)       -> ordered list of image paths (for perf runs)
  * load_eval_set(dataset, ...)     -> images, COCO ground truth, category ids (for mAP)

VisDrone and MOT17 annotations are converted on the fly to COCO format, with their
classes mapped onto COCO category ids so that COCO-pretrained models can be scored.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from pathlib import Path

import cv2
from pycocotools.coco import COCO

from . import DATA_DIR

DATASETS = ("coco", "visdrone", "mot17")

COCO_ROOT = DATA_DIR / "coco"
VISDRONE_ROOT = DATA_DIR / "visdrone_vid" / "VisDrone2019-VID-val"
MOT17_ROOT = DATA_DIR / "mot17" / "MOT17"

# COCO category ids (91-id space used by the official annotations)
PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK = 1, 2, 3, 4, 6, 8

# VisDrone class -> COCO category id
VISDRONE_TO_COCO = {
    1: PERSON,  # pedestrian
    2: PERSON,  # people
    3: BICYCLE,
    4: CAR,
    5: CAR,  # van
    6: TRUCK,
    9: BUS,
    10: MOTORCYCLE,  # motor
}
# Classes without a COCO equivalent: tricycle (7), awning-tricycle (8). Detectors usually
# call them bicycle/motorcycle, so they are marked "ignore" for those two categories
# instead of counting such detections as false positives.
VISDRONE_TRICYCLES = {7: (BICYCLE, MOTORCYCLE), 8: (BICYCLE, MOTORCYCLE)}
VISDRONE_IGNORE = {0, 11}  # ignored regions, others
VISDRONE_CATS = sorted(set(VISDRONE_TO_COCO.values()))

# MOT17 gt classes: 1 pedestrian (scored); 2 person on vehicle, 7 static person,
# 8 distractor, 12 reflection are ignored (detecting them is neither TP nor FP).
MOT17_IGNORE = {2, 7, 8, 12}
MOT17_CATS = [PERSON]


@dataclass(frozen=True)
class EvalImage:
    image_id: int
    path: Path


# --------------------------------------------------------------------------- sequences
def sequences(dataset: str, split: str = "train") -> list[str]:
    if dataset == "coco":
        return ["val2017"]
    if dataset == "visdrone":
        return sorted(p.name for p in (VISDRONE_ROOT / "sequences").iterdir() if p.is_dir())
    if dataset == "mot17":
        return sorted(p.name for p in (MOT17_ROOT / split).iterdir() if p.is_dir())
    raise ValueError(f"unknown dataset {dataset!r}, expected one of {DATASETS}")


def _seq_dir(dataset: str, seq: str) -> Path:
    if dataset == "coco":
        return COCO_ROOT / "val2017"
    if dataset == "visdrone":
        return VISDRONE_ROOT / "sequences" / seq
    for split in ("train", "test"):
        d = MOT17_ROOT / split / seq / "img1"
        if d.is_dir():
            return d
    raise FileNotFoundError(f"MOT17 sequence {seq!r} not found")


def frame_paths(dataset: str, seq: str | None = None) -> list[Path]:
    """Ordered frames of one sequence (default: the first one). COCO = all val2017 images."""
    seq = seq or sequences(dataset)[0]
    paths = sorted(_seq_dir(dataset, seq).glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no frames found for {dataset}/{seq}")
    return paths


# --------------------------------------------------------------------------- ground truth
def _quiet_coco(dataset_dict: dict | None = None, path: Path | None = None) -> COCO:
    with contextlib.redirect_stdout(io.StringIO()):
        if path is not None:
            return COCO(str(path))
        gt = COCO()
        gt.dataset = dataset_dict
        gt.createIndex()
        return gt


def _box(x, y, w, h, cat, iscrowd, ann_id, img_id) -> dict:
    return {
        "id": ann_id,
        "image_id": img_id,
        "category_id": cat,
        "bbox": [float(x), float(y), float(w), float(h)],
        "area": float(w) * float(h),
        "iscrowd": int(iscrowd),
    }


def _coco_eval_set(limit: int | None):
    gt = _quiet_coco(path=COCO_ROOT / "annotations" / "instances_val2017.json")
    ids = sorted(gt.getImgIds())[: limit or None]
    images = [EvalImage(i, COCO_ROOT / "val2017" / gt.imgs[i]["file_name"]) for i in ids]
    return images, gt, sorted(gt.getCatIds())


def _video_eval_set(dataset: str, seqs: list[str], limit_per_seq: int | None):
    images, img_entries, anns = [], [], []
    next_img, next_ann = 1, 1
    cat_ids = VISDRONE_CATS if dataset == "visdrone" else MOT17_CATS

    for seq in seqs:
        paths = frame_paths(dataset, seq)[: limit_per_seq or None]
        h, w = cv2.imread(str(paths[0])).shape[:2]
        frame_to_id = {}
        for p in paths:
            frame_to_id[int(p.stem)] = next_img
            images.append(EvalImage(next_img, p))
            img_entries.append({"id": next_img, "file_name": str(p), "width": w, "height": h})
            next_img += 1

        if dataset == "visdrone":
            ann_file = VISDRONE_ROOT / "annotations" / f"{seq}.txt"
        else:
            ann_file = _seq_dir(dataset, seq).parent / "gt" / "gt.txt"
            if not ann_file.exists():
                raise FileNotFoundError(f"{seq} has no public ground truth (test split?)")

        for line in ann_file.read_text().splitlines():
            v = line.split(",")
            frame = int(v[0])
            if frame not in frame_to_id:
                continue
            img_id = frame_to_id[frame]
            x, y, bw, bh = map(float, v[2:6])
            if dataset == "visdrone":
                score, cls = int(v[6]), int(v[7])
                if score == 0 or cls in VISDRONE_IGNORE:
                    targets = [(c, 1) for c in cat_ids]
                elif cls in VISDRONE_TRICYCLES:
                    targets = [(c, 1) for c in VISDRONE_TRICYCLES[cls]]
                elif cls in VISDRONE_TO_COCO:
                    targets = [(VISDRONE_TO_COCO[cls], 0)]
                else:
                    targets = []
            else:
                flag, cls = int(v[6]), int(v[7])
                if cls == 1 and flag == 1:
                    targets = [(PERSON, 0)]
                elif cls == 1 or cls in MOT17_IGNORE:
                    targets = [(PERSON, 1)]
                else:
                    targets = []
            for cat, crowd in targets:
                anns.append(_box(x, y, bw, bh, cat, crowd, next_ann, img_id))
                next_ann += 1

    cats = [{"id": c, "name": str(c)} for c in cat_ids]
    gt = _quiet_coco({"images": img_entries, "annotations": anns, "categories": cats})
    return images, gt, cat_ids


def load_eval_set(dataset: str, seqs: list[str] | None = None, limit: int | None = None):
    """Return (images, coco_gt, category_ids).

    limit: max images (COCO) or max frames per sequence (VisDrone / MOT17).
    """
    if dataset == "coco":
        return _coco_eval_set(limit)
    seqs = seqs or sequences(dataset, "train")
    return _video_eval_set(dataset, seqs, limit)


