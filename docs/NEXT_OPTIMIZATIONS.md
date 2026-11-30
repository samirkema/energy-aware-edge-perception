# F2G-Pose: next optimizations, after RADIO and MoE

**When:** these come **after** the two current tasks are done:
1. **RADIO**: a fast RADIO variant passes the feature check, and AUC50 is back at ≈ 29.6 (`notebooks/colab_f2g_optimization.ipynb`, sections 6–7). Expected: PyTorch FP16, `--radio-backend pytorch-fp16`.
2. **MoE**: the batched MoE is implemented and checked (`docs/MOE_TASK.md`, Step A, `--moe batched`).

The code below can be prepared earlier, but it must be **measured on top of both**. Otherwise the gains overlap and the paper cannot say how much each step adds.

## Where the time goes once RADIO and the MoE are done

Estimated from the 2026-11-29 T4 profile: 66.9 ms per object with the all-FP16 TensorRT RADIO, which is not usable, and ≈ 83 ms with PyTorch FP16 RADIO.

| Stage | ms per object | Notes |
|---|---|---|
| RADIO (PyTorch FP16) | ≈ 27 | done (RADIO task) |
| MoE transformer | ≈ 24 → ? | MoE task |
| **CPU pre-processing** | **18.5** | **nobody yet** (after the GPU outlier filter) |
| Heads + shape decoder | ≈ 6 | small |
| DGCNN, fusion, upload, decoding | ≈ 7 | small |

Each object is processed **alone, with a batch of 1**. At batch 1 the GPU is mostly waiting on kernel launches, not computing, and the CPU pre-processing is not overlapped with the GPU at all. The two tasks below attack exactly that. They are the two classic forms of parallelism of the course: **data parallelism** (Task 1) and **pipeline parallelism** (Task 2).

---

## Task 1: batch all the objects of a frame (data parallelism)

**Idea.** A ROPE frame contains several objects: 872 objects in 185 frames on our 10 scenes, i.e. **≈ 4.7 per frame**. A robot wants the pose of every visible object in the frame. Today we run the network once per object. Instead, stack all the objects of a frame and run the network **once per frame**: one RADIO call, one MoE pass and so on for the whole frame. The model already supports batches (F2G-Pose's own accuracy evaluator runs batches of 32).

**What to implement**

1. **`evaluation/bench/pose.py`, `preload_frames(split, data_root, manifest, n_frames, seed)`.**
   - Same as `preload_samples`, but it groups the records by `r["frame"]` (`load_records` gives `frame` and `object_id`).
   - It returns a list of frames, each a list of samples `(rgb, depth, K, mask, seed)`.
   - Keep whole frames only. Do not split a frame across two batches.
2. **`_frame_batch(est, clock, objects, ...)`.**
   - Prepare every object: `prepare` (CPU) or `pose_prep.prepare` (GPU).
   - Stack the four arrays of each observation along a new first axis. `obs.points`, `obs.rgb`, `obs.rows` and `obs.columns` have fixed shapes: `prepare` always samples exactly 1024 points (`n_points`) and resizes the crop to 336 × 336, so they stack without padding.
   - Run `est.model(points, rgb, rows, columns, return_shape=...)` **once**.
   - Decode each object `i` from row `i` of the outputs: `ret[2][i]` for the rotation (ortho6d), `ret[3][i] + obs_i.center` for the translation, `ret[4][i]` for the size.
3. **`run_perf(..., per_frame=True)`, and `pose-perf --per-frame` in `run.py`.**
   - Time per frame, and report **frames/s**, **objects/s**, **latency per frame**, **latency per object** (frame latency ÷ objects in the frame) and **GPU energy per object**.
   - Keep the per-stage timer: it already sums over a call.
   - The tag gets `-perframe`.
4. **Equivalence check, before timing.** For a few frames, compare the batched outputs with the same objects run one by one: rotation, translation, size and shape points. Expect differences around 1e-5 in FP32 (different kernel choices at batch > 1). If they are much larger, look for a per-sample operation that mixes the batch (e.g. a batch-norm in train mode, or a padding issue).

**What to measure.** Alternate the two configurations in rounds, as in the optimization notebook, on the final configuration (GPU pre-processing + fast RADIO + batched MoE). Run this pair 3 times:

```bash
python evaluation/run.py pose-perf --data-root $ROPE_ROOT --prep gpu --radio-backend pytorch-fp16 --moe batched --runs 2 --cooldown 30 --tag f2g-per-object
python evaluation/run.py pose-perf --data-root $ROPE_ROOT --prep gpu --radio-backend pytorch-fp16 --moe batched --per-frame --runs 2 --cooldown 30 --tag f2g-per-frame
```

Compare **objects/s** and **GPU energy per object**: the throughput metrics, where batching should win clearly. Also compare **latency per frame**, i.e. the time to have every pose of a frame. That is the latency a robot sees, and it should drop too, since the objects of a frame are not waiting for each other any more. Batching usually makes the latency of a **single** object slightly worse: report it too.

**Expected effect.** Large at batch 1 on a T4, because the network is launch-bound (many small kernels). The gain shrinks once CUDA Graphs (Task 3) remove most of the launch cost: measure Task 1 before and after Task 3.

---

## Task 2: overlap CPU pre-processing with the GPU (pipeline parallelism)

**Idea.** Today each object runs CPU pre-processing (≈ 18.5 ms), then the network on the GPU, then the next object: the GPU is idle while the CPU works, and the reverse. In a pipeline, the CPU prepares object (or frame) *n + 1* while the GPU runs the network on *n*. Throughput then goes from `1 / (CPU + GPU)` to `1 / max(CPU, GPU)`. Latency per object does not drop, and may rise a little because of queueing. This is the same trade-off as the detector pipelines (`results/report.md`, threaded vs sequential): report both.

**What to implement**

1. **A pose pipeline**, modelled on `evaluation/bench/pipelines.py` (`ThreadedPipeline`):
   - a producer (CPU) runs `prepare` on the next objects (or frames, with Task 1) and puts the ready observations in a **bounded queue** (depth 2);
   - the consumer (main thread, GPU) uploads, runs the network and decodes.
2. **Threads or processes.**
   - Start with one producer thread: NumPy releases the GIL in large array operations.
   - If the measured overlap is poor (CPU time still adds up), use a worker process, or a `torch.utils.data.DataLoader` with `num_workers=1–2` and `pin_memory=True`, which is how F2G-Pose's own evaluator loads data.
3. **Upload overlap (optional).** Pinned host memory plus `non_blocking=True` copies on a separate CUDA stream, so the next object's upload overlaps the current network. Order with `torch.cuda.Stream.wait_stream`.
4. **Which pre-processing.** The GPU outlier filter (`--prep gpu`) runs on the GPU and would compete with the network. The pipeline is most useful with the CPU pre-processing (`--prep cpu`). Measure both:
   - **pipelined CPU prep**, vs
   - **sequential GPU prep**, the current best.

   This comparison is itself a result: parallelize on the CPU, or move to the GPU?
5. **`pose-perf --pipeline {sequential,threaded}`.** Same metrics as now, plus objects/s at saturation, and the waiting time in the queue.

**What to measure.** Objects/s and GPU energy per object (throughput), and latency per object (it may rise). Measure with and without Task 1.

---

## Task 3: CUDA Graphs for the network after RADIO

This is Step C of `docs/MOE_TASK.md`. It becomes possible once the batched MoE has removed the 64 GPU-to-CPU synchronisations per object. Capture the network after RADIO (fusion, DGCNN, MoE transformer, heads) once per batch size, and replay it. It belongs to the MoE task, but **measure Task 1 before and after it**, since both reduce the launch overhead.

---

## Order and what each gives the paper

| Order | Task | Parallelism | Main metric | Who |
|---|---|---|---|---|
| 1 | RADIO FP16 / TensorRT | precision, compilation | latency, energy | RADIO task |
| 2 | Batched MoE (+ CUDA Graphs) | kernel-level, launch overhead | transformer time | MoE task |
| 3 | **Task 1: batch per frame** | **data** | objects/s, frame latency | whoever finishes first |
| 4 | **Task 2: CPU/GPU pipeline** | **pipeline** | objects/s at saturation | next |

**Final measurement for the paper.** One series on **one machine** (ideally the NVIDIA laptop), interleaved, adding one optimization at a time:

1. baseline;
2. \+ GPU pre-processing;
3. \+ fast RADIO;
4. \+ batched MoE;
5. \+ per-frame batching;
6. \+ pipeline.

Each row reports objects/s, latency per object and per frame, GPU energy per object, and AUC50 (accuracy must not change: Tasks 1 and 2 do not change the computation, so check it once on the final configuration).

**Not recommended before the deadline (12/04):**
- INT8 RADIO: FP16 in TensorRT already broke the features.
- Fewer active experts (top-1): changes the model and its accuracy.
- Optimizing the heads or DGCNN: ≈ 6 and 4 ms, little to gain.
