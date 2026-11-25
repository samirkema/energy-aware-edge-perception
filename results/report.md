# Evaluation report

## Accuracy

| Configuration | Dataset | Images | mAP@0.5:0.95 | mAP@0.5 | mAP small objects |
|---|---|---|---|---|---|
| yolo26n-pytorch-fp32-640 | coco | 5000 | 0.402 | 0.558 | 0.196 |
| yolo11n-pytorch-fp32-640 | coco | 5000 | 0.387 | 0.541 | 0.195 |
| yolo26n-pytorch-fp32-640-e2e | coco | 5000 | 0.401 | 0.556 | 0.197 |

## Latency, throughput, energy (mean ± std over runs)

| Configuration | Dataset | Runs | Latency (ms) | p95 (ms) | FPS | Energy/frame (mJ) |
|---|---|---|---|---|---|---|
| yolo26n-pytorch-fp32-640 | visdrone | 6 | 15.72 ± 0.68 | 22.60 ± 1.30 | 63.7 ± 2.8 | — |
| yolo11n-pytorch-fp32-640 | visdrone | 6 | 16.05 ± 0.83 | 22.48 ± 2.00 | 62.4 ± 3.4 | — |

![Mean latency (ms)](figures/latency_mean_ms.png)
![Throughput (FPS)](figures/fps.png)
![Latency distribution](figures/latency_boxplot.png)

## Comparison with baseline `yolo26n-pytorch-fp32-640`

| Configuration | Dataset | Speed-up | Energy reduction | p (paired t, latency) | p (Wilcoxon, latency) | Pairs |
|---|---|---|---|---|---|---|
| yolo11n-pytorch-fp32-640 | visdrone | 0.98× | — | 0.5149 | 0.6875 | 6 |

![Speed-up](figures/speedup.png)

![Pareto visdrone](figures/pareto_visdrone.png)

## Streaming (frames arriving as from a camera; mean ± std over runs)

Latency = from frame arrival to the output of its detections, waiting time included. "max" = frames sent as fast as the pipeline accepts them.

| Configuration | Pipeline | Arrival | Dataset | Runs | Throughput (FPS) | Latency (ms) | p95 (ms) | Dropped frames | Energy/frame (mJ) |
|---|---|---|---|---|---|---|---|---|---|
| yolo26n-pytorch-fp32-640 | sequential | 30 fps | visdrone | 6 | 30.0 ± 0.0 | 23.3 ± 0.7 | 30.5 ± 1.2 | 0.0 % | — |
| yolo26n-pytorch-fp32-640 | sequential | 60 fps | visdrone | 6 | 57.0 ± 0.3 | 20.2 ± 1.2 | 33.6 ± 0.5 | 5.0 % | — |
| yolo26n-pytorch-fp32-640 | sequential | max | visdrone | 6 | 65.3 ± 4.2 | 15.5 ± 1.0 | 22.0 ± 1.5 | 0.0 % | — |
| yolo26n-pytorch-fp32-640 | threaded | 30 fps | visdrone | 6 | 30.0 ± 0.0 | 27.0 ± 0.7 | 34.8 ± 0.8 | 0.0 % | — |
| yolo26n-pytorch-fp32-640 | threaded | 60 fps | visdrone | 6 | 58.9 ± 1.2 | 30.3 ± 5.0 | 60.2 ± 15.6 | 1.7 % | — |
| yolo26n-pytorch-fp32-640 | threaded | max | visdrone | 6 | 84.6 ± 6.4 | 47.3 ± 3.6 | 60.9 ± 8.5 | 0.0 % | — |
| yolo11n-pytorch-fp32-640 | sequential | 30 fps | visdrone | 6 | 29.8 ± 0.4 | 24.5 ± 1.2 | 34.6 ± 8.3 | 0.7 % | — |
| yolo11n-pytorch-fp32-640 | sequential | 60 fps | visdrone | 6 | 59.7 ± 0.5 | 18.5 ± 1.5 | 28.1 ± 3.7 | 0.5 % | — |
| yolo11n-pytorch-fp32-640 | sequential | max | visdrone | 6 | 75.1 ± 1.2 | 13.4 ± 0.2 | 18.6 ± 0.2 | 0.0 % | — |
| yolo11n-pytorch-fp32-640 | threaded | 30 fps | visdrone | 6 | 30.0 ± 0.0 | 26.3 ± 1.0 | 31.8 ± 1.4 | 0.0 % | — |
| yolo11n-pytorch-fp32-640 | threaded | 60 fps | visdrone | 6 | 58.2 ± 4.3 | 26.4 ± 13.6 | 47.4 ± 44.8 | 3.0 % | — |
| yolo11n-pytorch-fp32-640 | threaded | max | visdrone | 6 | 74.3 ± 2.5 | 53.7 ± 1.8 | 76.3 ± 6.8 | 0.0 % | — |

### Pipelines compared with sequential mode (same model, same arrival rate)

| Configuration | Pipeline | Arrival | Dataset | Throughput gain | Latency (ratio) | p (paired t, throughput) | p (paired t, latency) | Pairs |
|---|---|---|---|---|---|---|---|---|
| yolo26n-pytorch-fp32-640 | threaded | 30 fps | visdrone | 1.00× | 1.16× | 0.7581 | 0.0006 | 6 |
| yolo26n-pytorch-fp32-640 | threaded | 60 fps | visdrone | 1.03× | 1.50× | 0.0094 | 0.0069 | 6 |
| yolo26n-pytorch-fp32-640 | threaded | max | visdrone | 1.29× | 3.05× | 0.0006 | 0.0000 | 6 |
| yolo11n-pytorch-fp32-640 | threaded | 30 fps | visdrone | 1.01× | 1.07× | 0.2816 | 0.0046 | 6 |
| yolo11n-pytorch-fp32-640 | threaded | 60 fps | visdrone | 0.98× | 1.43× | 0.4573 | 0.2028 | 6 |
| yolo11n-pytorch-fp32-640 | threaded | max | visdrone | 0.99× | 4.00× | 0.4000 | 0.0000 | 6 |

![Streaming: throughput vs latency](figures/stream_tradeoff.png)


_Wilcoxon: requires at least 6 paired runs. Energy "—": no counter available (e.g. macOS)._