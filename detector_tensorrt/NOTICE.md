# Code and artifact provenance

`evaluation/bench/{accuracy,datasets,detectors,records,timing,__init__}.py` and `scripts/square_detector.py` are carried over from this project's existing `yolo-workflow/yolo-baseline` evaluation workflow. Its upstream reference is [energy-aware-edge-perception](https://github.com/samirkema/energy-aware-edge-perception). The portable setup, orchestration, health checks and reporting are additions for this project. No third-party package code or binary library is bundled.

Ultralytics, PyTorch, NVIDIA TensorRT and COCO retain their own licenses and terms. Setup downloads dependencies and data from their official providers. The repository does not contain the TensorRT SDK, datasets, model weights, personal machine paths or earlier experimental artifacts.

The YOLO11n expected SHA-256 is taken from the project's existing pretrained checkpoint: `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. The public download is checked against it; a mismatch stops preparation.
