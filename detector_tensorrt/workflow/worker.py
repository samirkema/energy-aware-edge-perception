"""One fresh process per export, accuracy evaluation or performance repetition."""
import json
import shutil
import statistics
import time
from pathlib import Path

from .common import ROOT, clocks, compare_clocks, digest, write_csv, write_json


def weights_for(tag, run):
    return ROOT/'models/weights/yolo11n.pt' if tag.startswith('pytorch') else run/'engines'/tag/'yolo11n.engine'


def build_export(tag, run):
    from ultralytics import YOLO
    from .health import gpu_info
    info = gpu_info()
    dest = run/'engines'/tag
    dest.mkdir(parents=True, exist_ok=False)
    weight = dest/'yolo11n.pt'
    shutil.copy2(ROOT/'models/weights/yolo11n.pt', weight)
    kwargs = dict(format='engine', quantize=16 if tag == 'trt_fp16' else 8,
                  imgsz=640, batch=1, dynamic=False, device=0, workspace=2, opset=17, nms=False)
    if tag == 'trt_int8':
        kwargs.update(data=str(ROOT/'data/calibration/calibration.yaml'), fraction=1.0)
    engine = Path(YOLO(str(weight), task='detect').export(**kwargs))
    if not engine.is_file():
        raise RuntimeError(f'Engine export did not create {engine}')
    write_json(dest/'build.json', {'hardware': info, 'export': kwargs,
                                 'weights_sha256': digest(weight), 'engine_sha256': digest(engine),
                                 'data_manifest_sha256': digest(ROOT/'data/manifest.json')})


def detector(tag, run, conf):
    from scripts.square_detector import SquareDetector
    from .health import gpu_info
    gpu_info()
    return SquareDetector(weights=str(weights_for(tag, run)), half=tag == 'pytorch_fp16',
                          device='cuda:0', imgsz=640, conf=conf, iou=.7, max_det=300)


def accuracy(tag, run, limit=None):
    from bench.accuracy import evaluate
    evaluate(detector(tag, run, .001), 'coco', tag, limit=limit, out_dir=run)


def perf(tag, run, repeat, min_seconds=30):
    import cv2
    import numpy as np
    import torch
    from bench.timing import FrameTimer
    from .health import PowerTrace
    out = run/f'repeat-{repeat}'/tag
    out.mkdir(parents=True, exist_ok=False)
    images = sorted((ROOT/'data/coco/val2017').glob('*.jpg'))[:300]
    if len(images) != 300:
        raise ValueError('Expected 300 preloaded COCO frames')
    imgs = [cv2.imread(str(p)) for p in images]
    if any(im is None for im in imgs):
        raise ValueError('Image decoding failed')
    det = detector(tag, run, .25)
    # First prediction initializes the engine; then warm for >=100 calls AND 10 s.
    det.predict(imgs[0])
    warm_start = time.perf_counter()
    warmed = 0
    while warmed < 100 or time.perf_counter()-warm_start < 10:
        det.predict(imgs[warmed % 300])
        warmed += 1
    timer = FrameTimer('cuda:0')
    timer.sync()
    energy = PowerTrace()
    energy.start()
    start = clocks()
    rows = []
    try:
        while len(rows) < 1000 or time.perf_counter()-start['perf'] < min_seconds:
            i = len(rows)
            pred, wall, evt = timer.measure(det.predict, imgs[(100+i) % 300])
            rows.append({'frame': i, 'image': images[(100+i) % 300].name,
                         'wall_ms': wall, 'cuda_event_ms': evt, 'detections': len(pred), **pred.stages_ms})
        timer.sync()
    finally:
        end = clocks()
        clock_check = compare_clocks(start, end)
        measured = energy.stop(out, max(1, len(rows)), clock_check)
    write_json(out/'clock.json', clock_check)
    write_csv(out/'frames.csv', rows)
    latency = [r['wall_ms'] for r in rows]
    row = {'tag': tag, 'repeat': repeat, 'frames': len(rows), 'warmup_frames': warmed,
           'window_s': end['perf']-start['perf'], 'clock_consistent': clock_check['consistent'],
           'fps': len(rows)/(end['perf']-start['perf']), 'latency_mean_ms': statistics.mean(latency),
           'latency_p95_ms': float(np.percentile(latency, 95)),
           'energy_gpu_J_per_frame': measured['gpu_J_per_frame'], 'energy_status': measured['status'],
           'pre_mean_ms': statistics.mean(r['pre_ms'] for r in rows),
           'infer_mean_ms': statistics.mean(r['infer_ms'] for r in rows),
           'post_mean_ms': statistics.mean(r['post_ms'] for r in rows)}
    write_json(out/'result.json', row)
    print(json.dumps(row, indent=2), flush=True)
    if not clock_check['consistent']:
        raise RuntimeError('Clock disagreement during measurement. Raw results saved; run stopped.')
