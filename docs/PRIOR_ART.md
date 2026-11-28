# Prior art: DNN inference scheduling (provisional)

**Status: provisional.** The team guide asks to read the prior-art links in `project.md`, which is not in this repository. This table covers well-known systems from general knowledge. It must be checked against the `project.md` links and each paper before it is cited. The descriptions stay at the level of each paper's main mechanism; no numbers are quoted.

| System (venue) | Problem | Scheduling mechanism | Assumptions / hardware | Compared against | What our candidate would add |
|---|---|---|---|---|---|
| Clipper (NSDI 2017) | Low-latency prediction serving across ML frameworks | Adaptive batching under a latency objective; model selection and caching layers | Server cluster; independent requests | Framework-native serving (e.g. TensorFlow Serving) | One edge laptop; energy per frame as an objective; a multi-stage perception pipeline |
| Nexus (SOSP 2019) | GPU cluster serving for DNN video analysis | Batch-aware placement of models on GPUs ("squishy bin packing"), prefix batching | Many GPUs, many applications | Clipper and other serving systems | Single GPU shared by heterogeneous stages (detector + 6D pose) |
| Clockwork (OSDI 2020) | Predictable tail latency for DNN serving | DNN execution times are predictable, so a central controller schedules each request against its deadline and rejects requests that cannot meet it | GPU servers; the controller owns all execution | Clipper, INFaaS-style systems | Deadline and energy together; CPU pre-processing and RGB-D registration stages |
| PipeSwitch (OSDI 2020) | Fast switching between DNN tasks on one GPU | Pipelined model transfer and memory management for sub-second context switches | Training and inference sharing GPUs | Stop-and-start switching, MPS | Not about switching cost: we fix models and schedule frames and stages |
| INFaaS (USENIX ATC 2021) | Model-less inference serving | Automatically picks a model variant (e.g. precision, hardware) per query requirement, with autoscaling | Cloud cluster with variant zoo | Systems that need a fixed variant | Variant choice (FP32/FP16/INT8) driven by the measured energy/latency trade-off on one device |
| REEF (OSDI 2022) | Real-time and best-effort DNN tasks on one GPU | Kernel-level preemption of best-effort work and concurrent execution | GPU-level preemption support | Non-preemptive GPU sharing | We only order and batch requests from the host; no kernel preemption |
| Shepherd (NSDI 2023) | SLO-aware serving at scale with high goodput | Preemptive, goodput-oriented request scheduling across a GPU cluster | Large clusters, bursty load | Clockwork, Nexus-style schedulers | Edge single-device setting; energy measured alongside goodput |

## What is and is not new here

- **Not novel by itself:**
  - threaded pipelines;
  - FIFO, EDF or fixed batching;
  - dropping requests that missed their deadline.

  Each is standard. The prototypes in `scheduling/` are **baselines** for comparison.
- **Candidate difference (unverified):** joint latency/deadline and GPU-energy control on **one edge GPU** that runs a **heterogeneous perception pipeline** (YOLO detection, then F2G-Pose 6D pose with RADIO, DGCNN and a transformer). The pipeline also has measured CPU stages (pre-processing; RGB-D depth registration, about 9 ms per frame on CPU in `pose_inputs/`). The control knobs would be precision (FP32/FP16/INT8), which stage runs where, frame skipping and batching.
- **Evidence still needed** before claiming anything:
  - measured per-stage traces on the laptop GPU (shared trace contract);
  - measured batch costs;
  - matched energy measurements;
  - a comparison against the baselines above.

## Methodology and limitations (from verified measurements only)

- **Statistics:** the unit of analysis is the run (`tools/analyze_runs.py`). Intervals are 95 % Student-t intervals over runs. Runs from different sessions, devices or power modes are never pooled. The Colab T4 baseline differs between days, so sessions stay separate.
- **Replay:** `scheduling/` replays measured batch-1 service times. The only ones available today are YOLO26n frame by frame on a MacBook Air M2 (MPS). Batch policies run only with explicitly synthetic batch costs.
- **What replay cannot show:** real CUDA concurrency, memory behaviour, energy savings or GPU speed-up.
