"""Reference pipelined detector: 3 stages in 3 threads, linked by bounded queues.

    [pre]  CPU  : letterbox, HWC uint8 -> tensor (pinned memory on CUDA)
    [gpu]  GPU  : upload, normalise, network, NMS, rescale boxes     (own CUDA stream)
    [post] CPU  : wait for the GPU work of that frame, copy results to host

While frame n runs on the GPU, frame n+1 is letterboxed and frame n-1 is copied back.
The model, weights and pre/post-processing are exactly those of UltralyticsDetector,
so detections are identical; only the scheduling changes. This is the minimal version
of the proposal's pipeline and a template for the optimisation team (replace the [gpu]
stage with TensorRT, add streams, ...).
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np
import torch

from .detectors import Detections, UltralyticsDetector

_STOP = object()


class ThreadedPipeline:
    pipeline = "threaded"

    def __init__(self, depth: int = 2, **kwargs):
        self.det = UltralyticsDetector(**kwargs)
        self.name, self.device = self.det.name, self.det.device
        self.depth = depth
        # One normal call builds Ultralytics' predictor with the same settings (conf, NMS, half...).
        self.det.predict(np.zeros((480, 640, 3), np.uint8))
        self.p = self.det.model.predictor
        self.cuda = self.device.startswith("cuda")
        self.gpu_stream = torch.cuda.Stream() if self.cuda else None

        self._q_pre: queue.Queue = queue.Queue(maxsize=depth)
        self._q_gpu: queue.Queue = queue.Queue(maxsize=depth)
        self._q_post: queue.Queue = queue.Queue(maxsize=depth)
        self._out: queue.Queue = queue.Queue()
        self._errors: list[BaseException] = []
        self._threads = [
            threading.Thread(target=self._guard, args=(f,), name=f"pipe-{f.__name__}", daemon=True)
            for f in (self._pre, self._gpu, self._post)
        ]
        for t in self._threads:
            t.start()

    # ------------------------------------------------------------------ interface
    def submit(self, frame_id: int, img_bgr: np.ndarray) -> None:
        self._raise()
        self._q_pre.put((frame_id, img_bgr, {}))  # blocks when the pipeline is full

    def get(self, timeout: float):
        self._raise()
        try:
            return self._out.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        self._q_pre.put(_STOP)
        for t in self._threads:
            t.join(timeout=10)

    def info(self) -> dict:
        return {**self.det.info(), "pipeline": self.pipeline, "pipeline_depth": self.depth}

    # ------------------------------------------------------------------ stages
    def _guard(self, fn):
        try:
            fn()
        except BaseException as e:  # surfaced to the caller by submit()/get()
            self._errors.append(e)

    def _raise(self):
        if self._errors:
            raise RuntimeError(f"pipeline stage failed: {self._errors[0]!r}") from self._errors[0]

    def _pre(self):
        while (item := self._q_pre.get()) is not _STOP:
            fid, img, ms = item
            t = time.perf_counter()
            x = torch.from_numpy(self.p.pre_transform([img])[0]).unsqueeze(0)
            if self.cuda:
                x = x.pin_memory()
            ms["pre_ms"] = (time.perf_counter() - t) * 1e3
            self._q_gpu.put((fid, img, x, ms))
        self._q_gpu.put(_STOP)

    def _gpu(self):
        ctx = torch.cuda.stream(self.gpu_stream) if self.cuda else _nullctx()
        with ctx, torch.inference_mode():
            while (item := self._q_gpu.get()) is not _STOP:
                fid, img, x, ms = item
                t = time.perf_counter()
                im = x.to(self.p.device, non_blocking=True).permute(0, 3, 1, 2).flip(1)
                im = (im.half() if self.p.model.fp16 else im.float()).div_(255)
                r = self.p.postprocess(self.p.inference(im), im, [img])[0]
                done = None
                if self.cuda:
                    done = torch.cuda.Event()
                    done.record(self.gpu_stream)
                ms["gpu_submit_ms"] = (time.perf_counter() - t) * 1e3  # time to enqueue, not GPU time
                self._q_post.put((fid, x, r, done, ms))
        self._q_post.put(_STOP)

    def _post(self):
        while (item := self._q_post.get()) is not _STOP:
            fid, _x, r, done, ms = item
            t = time.perf_counter()
            if done is not None:
                done.synchronize()
            b = r.boxes
            det = Detections(
                xyxy=b.xyxy.cpu().numpy(),
                conf=b.conf.cpu().numpy(),
                cls=b.cls.cpu().numpy().astype(int),
                stages_ms={**ms, "post_ms": (time.perf_counter() - t) * 1e3},
            )
            self._out.put((fid, det))


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
