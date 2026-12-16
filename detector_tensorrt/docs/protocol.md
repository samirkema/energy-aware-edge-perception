# Comparison protocol

Four configurations use the same YOLO11n weights, square 640×640 input, batch 1, IoU 0.7 and maximum 300 detections. PyTorch FP16 uses the same checkpoint. Both TensorRT engines are built locally with TensorRT 10.9, workspace 2 GiB, ONNX opset 17, static shapes and no embedded NMS. This is a deployment comparison, not a new model or parallel algorithm.

COCO accuracy uses all 5,000 validation images at confidence 0.001. Prediction coordinates and scores are rounded identically to the original harness before pycocotools evaluation. Accuracy is evaluated once per configuration; no accuracy uncertainty is claimed.

Performance uses confidence 0.25. The first 300 validation filenames are sorted and decoded into RAM. Model initialization precedes warmup. Warmup lasts at least 100 predictions and ten seconds. Each fresh process then runs at least 1,000 predictions and 30 seconds, cycling the same images. The frame list and actual counts are saved. The five rounds rotate configuration order and wait ten seconds between jobs; this pause does not guarantee equal temperatures.

Wall latency includes prediction/preprocessing/transfers/postprocessing and CPU output conversion. FPS additionally includes per-frame bookkeeping and timing overhead. Initialization, decoding, drawing and saved-output writing are excluded. CUDA events span the prediction call and are not labeled pure model compute. TF32 is disabled. These settings differ from the earlier shorter laptop runs, so do not pool them.

Energy records 100 ms samples of NVML power and the cumulative energy counter, including timestamps and query errors. Trapezoidal power integration is accepted only when both methods are available, their energy totals agree within 20%, no gross power spikes (>500 W on this laptop/desktop class), no slow queries (>100 ms), no sampling gaps (>1 s), no counter reversals, and the run's clocks agree within 1%. These are conservative diagnostic thresholds. Passing does not establish absolute sensor accuracy. CPU energy is not collected. Report no energy mean if even one of the five repetitions fails; preserve every raw trace.

The default calibration is the first 512 sorted COCO train2017 image IDs, disjoint from val2017. This is a changed calibration domain from the old AgiBot run and must be disclosed. Custom calibration accepts exactly 512 images and rejects byte-identical validation images. Use the original image set and verify its manifest when comparing matched INT8 configurations. Data/weight/engine hashes and export settings accompany each run.

Reporting uses mean ± sample standard deviation across runs. Frames within one run are not independent repetitions. Report missing energy as unavailable, never zero. A smoke test evaluates only 20 accuracy images and one performance repeat and is labeled accordingly. Save reports separately by hardware, environment and calibration source. The desktop result alone does not prove laptop performance or energy behavior.

The laptop's existing accuracy results remain reference evidence; its energy telemetry showed impossible spikes on Windows and WSL, and later clock diagnostics disagreed. Desktop validation is intended to resolve measurement feasibility, not retroactively correct the old measurements.
