"""Streaming interface, for pipelines that overlap several frames.

`Detector.predict()` handles one frame from start to finish, so a pipeline measured
through it can never overlap frames. A pipelined system (CUDA multi-stream, stage
threads, ...) implements `StreamingDetector` instead:

    class MyPipeline:
        name = "yolo26n-trt-3streams"
        device = "cuda:0"
        def submit(self, frame_id: int, img_bgr: np.ndarray) -> None: ...
            # hand the frame to the pipeline and return quickly; may block if it is full
        def get(self, timeout: float) -> tuple[int, Detections] | None: ...
            # next finished frame (any order), or None after `timeout` seconds
        def close(self) -> None: ...
        def info(self) -> dict: ...

An adaptive controller reports the configuration it picked for each frame in
`Detections.meta["mode"]`; the stream runner logs it frame by frame.

Plain `Detector`s are wrapped in `SequentialStream`, which is the reference: no overlap.
"""

from __future__ import annotations

import importlib
import queue
from typing import Protocol

import numpy as np

from .detectors import Detections, Detector, load_detector


class StreamingDetector(Protocol):
    name: str
    device: str

    def submit(self, frame_id: int, img_bgr: np.ndarray) -> None: ...

    def get(self, timeout: float) -> tuple[int, Detections] | None: ...

    def close(self) -> None: ...

    def info(self) -> dict: ...


class SequentialStream:
    """A plain Detector seen as a stream: each frame is processed inside submit(), no overlap."""

    pipeline = "sequential"

    def __init__(self, detector: Detector):
        self.detector = detector
        self.name, self.device = detector.name, detector.device
        self._out: queue.Queue = queue.Queue()

    def submit(self, frame_id: int, img_bgr: np.ndarray) -> None:
        self._out.put((frame_id, self.detector.predict(img_bgr)))

    def get(self, timeout: float):
        try:
            return self._out.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        pass

    def info(self) -> dict:
        return {**self.detector.info(), "pipeline": self.pipeline}


PIPELINES = {
    "sequential": None,
    "threaded": "bench.pipelines:ThreadedPipeline",
}


def load_stream(pipeline: str, detector_spec: str | None, **kwargs) -> StreamingDetector:
    """pipeline = 'sequential' | 'threaded' | 'package.module:ClassName'.

    'sequential' wraps the detector given by --detector (Ultralytics by default).
    A custom class may implement either interface: a plain Detector is wrapped.
    """
    if pipeline == "sequential":
        return SequentialStream(load_detector(detector_spec, **kwargs))
    spec = PIPELINES.get(pipeline, pipeline)
    module, _, cls = spec.partition(":")
    obj = getattr(importlib.import_module(module), cls)(**kwargs)
    return obj if hasattr(obj, "submit") else SequentialStream(obj)
