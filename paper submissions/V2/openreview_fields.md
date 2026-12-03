# OpenReview fields (draft, 2026-12-03)

Update the abstract and TL;DR once person A's results (GPU pre-processing, per-frame batching, energy, final AUC50) are in. OpenReview takes plain text: no LaTeX.

## Title

Toward On-Board Drone Perception: Profiling-Guided Parallelization of a Foundation-Model 6D Pose Estimator

## Keywords

GPU inference, TensorRT, mixed precision, mixture-of-experts, 6D pose estimation, edge computing, drones, energy efficiency

## TL;DR

Profiling-guided parallelization (TensorRT backbone, synchronization-free batched mixture-of-experts) makes a foundation-model 6D pose estimator 1.80x faster on a laptop GPU with unchanged outputs, and we measure how far a detection + pose chain is from a drone's latency and power budget.

## Abstract (current results only)

Drones must perceive their surroundings on board within a latency budget set by flight speed and a power budget set by battery capacity. Lightweight 2D detectors can meet this budget once compiled into reduced-precision engines, but richer perception, such as category-level 6D object pose estimation from RGB-D, relies on foundation-model backbones whose compute cost is substantially higher. We study how far profiling-guided parallelization can bring such a model toward a drone budget. Using a stage-level profile of F2G-Pose, we map each bottleneck to a form of parallelism: its frozen RADIO ViT-L backbone is compiled into a TensorRT engine guarded by feature- and output-level correctness checks, its mixture-of-experts (MoE) layers are rewritten as synchronization-free batched kernels, and objects within a frame are processed as a batch. On a laptop RTX 5060 GPU, compiling the backbone (FP32) and batching the MoE layers make F2G-Pose 1.80x faster end to end (120.8 to 67.1 ms per object; 1.83x in a rerun after a host-clock fix), with outputs matching the original model; the batched MoE lowers GPU energy per object by 4.3% and leaves AUC50 unchanged on a 186-object ROPE subset. On the same GPU, TensorRT FP16 accelerates YOLO11n by 3.12x and reduces GPU energy per frame by 68% without a measurable change in COCO mAP. The detector thus fits a 10 Hz drone budget; the pose estimator, at 3.1 frames per second with 4.7 objects per frame, does not, and closing that gap requires changing the model, not only its execution.
