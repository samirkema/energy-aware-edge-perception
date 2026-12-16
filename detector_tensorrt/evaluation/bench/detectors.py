"""Detector interface.

Any model or pipeline can be benchmarked as long as it implements `Detector`:

    class MyPipeline:
        name = "yolo26n-trt-int8-fusedpre"
        device = "cuda:0"
        def predict(self, img_bgr: np.ndarray) -> Detections: ...
        def info(self) -> dict: ...

and is passed to the CLI with  --detector my_module:MyPipeline  (constructor receives
the same keyword arguments as UltralyticsDetector).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

BACKENDS = {
    ".pt": "pytorch",
    ".onnx": "onnxruntime",
    ".engine": "tensorrt",
    ".mlpackage": "coreml",
    ".torchscript": "torchscript",
    "_openvino_model": "openvino",
}


@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4) pixels in the original image
    conf: np.ndarray  # (N,)
    cls: np.ndarray  # (N,) COCO 80-class index (0 = person)
    stages_ms: dict = field(default_factory=dict)  # optional per-stage timings
    meta: dict = field(default_factory=dict)  # optional, e.g. {"mode": "int8-480"} for an adaptive controller

    def __len__(self) -> int:
        return len(self.conf)


class Detector(Protocol):
    name: str
    device: str

    def predict(self, img_bgr: np.ndarray) -> Detections: ...

    def info(self) -> dict: ...


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def backend_of(weights: str | Path) -> str:
    s = str(weights).rstrip("/")
    for suffix, backend in BACKENDS.items():
        if s.endswith(suffix):
            return backend
    return "unknown"


class UltralyticsDetector:
    """YOLO26 / YOLO11 / ... through Ultralytics (PyTorch, ONNX, TensorRT, CoreML)."""

    def __init__(
        self,
        weights: str,
        imgsz: int = 640,
        device: str | None = None,
        half: bool = False,
        conf: float = 0.25,
        iou: float = 0.7,
        max_det: int = 300,
        nms_free: bool = False,
        **_,
    ):
        from ultralytics import YOLO

        self.weights = str(weights)
        self.model = YOLO(self.weights, task="detect")
        self.device = device or default_device()
        self.imgsz, self.half, self.conf, self.iou, self.max_det = imgsz, half, conf, iou, max_det
        # YOLO26 has a one-to-one (NMS-free) head, but Ultralytics only uses it with nms=False;
        # by default it runs the one-to-many head + NMS like YOLO11.
        self.nms_free = nms_free
        self.backend = backend_of(self.weights)
        self.name = Path(self.weights).name.split(".")[0]

    def predict(self, img_bgr: np.ndarray) -> Detections:
        r = self.model.predict(
            img_bgr,
            imgsz=self.imgsz,
            device=self.device,
            quantize=16 if self.half else None,
            nms=False if self.nms_free else None,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            verbose=False,
        )[0]
        b = r.boxes
        return Detections(
            xyxy=b.xyxy.cpu().numpy(),
            conf=b.conf.cpu().numpy(),
            cls=b.cls.cpu().numpy().astype(int),
            stages_ms={
                "pre_ms": r.speed.get("preprocess"),
                "infer_ms": r.speed.get("inference"),
                "post_ms": r.speed.get("postprocess"),
            },
        )

    def info(self) -> dict:
        model = getattr(self.model, "model", None)
        params = None
        if isinstance(model, torch.nn.Module):
            params = sum(p.numel() for p in model.parameters())
        return {
            "model": self.name,
            "weights": self.weights,
            "backend": self.backend,
            "device": self.device,
            "imgsz": self.imgsz,
            "half": self.half,
            "params": params,
            "nms_free": self.nms_free,
        }


def load_detector(spec: str | None, **kwargs) -> Detector:
    """spec=None -> UltralyticsDetector, otherwise 'package.module:ClassName'."""
    if not spec:
        return UltralyticsDetector(**kwargs)
    module, _, cls = spec.partition(":")
    return getattr(importlib.import_module(module), cls)(**kwargs)
