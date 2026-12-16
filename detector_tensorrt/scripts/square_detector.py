"""Fixed-square adapter for evaluation/run.py; preserves the existing detector.

Usage: --detector scripts.square_detector:SquareDetector (PYTHONPATH=project root).
"""
from bench.detectors import Detections, UltralyticsDetector


class SquareDetector(UltralyticsDetector):
    def predict(self, img_bgr):
        result = self.model.predict(
            img_bgr, imgsz=self.imgsz, rect=False, batch=1,
            device=self.device, quantize=16 if self.half else None,
            conf=self.conf, iou=self.iou, max_det=self.max_det,
            save=False, save_txt=False, verbose=False,
        )[0]
        boxes = result.boxes
        return Detections(
            xyxy=boxes.xyxy.cpu().numpy(),
            conf=boxes.conf.cpu().numpy(),
            cls=boxes.cls.cpu().numpy().astype(int),
            stages_ms={
                "pre_ms": result.speed.get("preprocess"),
                "infer_ms": result.speed.get("inference"),
                "post_ms": result.speed.get("postprocess"),
            },
        )

    def info(self):
        return {**super().info(), "rect": False, "batch": 1}
