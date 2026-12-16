# Detector development notes

Early detector measurements and helper scripts, kept for reference. **None of these numbers is in the paper**: the paper's detector results come from the RTX 5060 ([`results/yolo-rtx5060/`](../results/yolo-rtx5060/)).

Run every command from the root of the repository.

## Videos for live tests

VisDrone2019-VID and MOT17 are videos, but are distributed as one JPEG per frame. `scripts/make_videos.py` rebuilds one `.mp4` per sequence (H.264, native resolution and frame rate) in `data/videos/visdrone/` and `data/videos/mot17/`:

```bash
python3 scripts/make_videos.py                     # after scripts/download_data.sh; --max-width 1920 to shrink the 4K drone videos
yolo predict model=models/weights/yolo26n.pt source=data/videos/visdrone/uav0000086_00000_v.mp4 show=True
```

`show=True` opens a window with the boxes and labels drawn live; `save=True` writes the annotated video to `runs/detect/`. Frame rates come from MOT17's `seqinfo.ini` (14, 25 or 30 fps); VisDrone-VID publishes none, so 30 fps is used. These videos are for watching; the measurements (`perf`, `stream`) keep reading the frames directly.

## First results: accuracy on COCO val2017 (5,000 images)

| Model | mAP@0.5:0.95 | mAP@0.5 |
|---|---|---|
| YOLO26n (with NMS) | 0.402 | 0.558 |
| YOLO26n (NMS-free, `--nms-free`) | 0.401 | 0.556 |
| YOLO11n | 0.387 | 0.541 |

## First speed measurements (MacBook Air M2, on battery, VisDrone, 6 runs) — indicative only

| Model | Frame by frame (`perf`) | Saturated stream, sequential | Saturated stream, 3-thread pipeline |
|---|---|---|---|
| YOLO26n | 15.7 ms, 64 FPS | 65 FPS, p95 22 ms | 85 FPS (×1.29), p95 61 ms |
| YOLO11n | 16.1 ms, 62 FPS | 75 FPS, p95 19 ms | 74 FPS (×0.99), p95 76 ms |

The pipeline only gains throughput at the cost of latency (frames wait in the queues), and only when the GPU is not already the bottleneck. At 30 fps, both modes keep up without dropping frames. Details in [`results/report.md`](../results/report.md).
