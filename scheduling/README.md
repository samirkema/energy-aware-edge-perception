# Baseline scheduling and trace replay (teammate 2, CPU only)

FIFO, earliest-deadline-first (EDF) and fixed batching behind one interface, replayed by a discrete-event simulator. These are **baselines**, not the project's contribution (see [docs/PRIOR_ART.md](../docs/PRIOR_ART.md)).

```bash
python3 -m pytest scheduling/tests -q    # 14 tests
python3 -m scheduling.replay --trace-dir results/perf/yolo26n-pytorch-fp32-640/visdrone \
  --rates 20 40 60 70 80 100 --slo-ms 50 --out results/scheduling/measured_yolo26n_mac
python3 -m scheduling.replay --synthetic-batch-costs "1:13,2:17,3:21,4:25" --batch 4 --batch-wait-ms 10 \
  --rates 20 40 60 80 100 120 140 --slo-ms 50 --out results/scheduling/synthetic_batching
```

## Interface

`Policy.choose(ready, now_ms, limits, input_done) -> [request_id, ...]` is called whenever the accelerator is idle. Returning `[]` means wait. A waiting policy can ask to be called again at a given time with `wake_at`.

| Policy | Order | Notes |
|---|---|---|
| `FIFO` | arrival time, then request id | batch 1 |
| `EDF` | deadline (none = last), then arrival, then id | with `drop_expired`, a request whose deadline has passed is **dropped** before it starts |
| `FixedBatch(size, max_wait_ms)` | FIFO | starts a batch once `size` requests are ready, or once the oldest has waited `max_wait_ms`, or when input has ended (final partial batch) |

`Limits` sets `queue_capacity` (admitted but not yet started; an arrival beyond it is **rejected**), `max_batch` and `drop_expired`. All ties are deterministic.

**Costs:**
- `CostTable({batch_size: ms}, source, measured)` gives the accelerator time per batch size. It **never extrapolates**: a batch size missing from the table raises, because a batch's cost is not the batch-1 cost divided by the batch size.
- `TraceCost` replays measured batch-1 times in order.

**Failures:** `fail(batch) -> reason` injects executor failures. The whole batch is marked `failed` with that reason.

## Simulated model and its simplifications

1. Arrival, then admission into the bounded queue, or `rejected`.
2. Pre-processing on `pre_workers` CPU workers, at a fixed `pre_ms` each.
3. Ready queue. The policy picks a batch whenever the **single accelerator** is idle.
4. The accelerator is busy for `cost(batch)`, then the requests are `completed` (or `failed`).

Simplifications:
- one accelerator, and batches never overlap;
- no CUDA streams;
- pre-processing has a fixed cost;
- the measured `infer_ms + post_ms` includes whatever transfers the original run had, and nothing more;
- **no real CUDA concurrency, memory behaviour or energy is modelled.** Replay cannot establish GPU speed-up or energy savings.

**Time handling:** all events of one instant are handled before the policy decides, so simultaneous arrivals (bursts) are seen together. Requests unfinished at the end of the window are `pending` (censored), unless `drain=True`.

**Metrics:**
- end-to-end latency = completion − arrival;
- on time = completion ≤ deadline;
- **goodput** = on-time completions / window seconds;
- deadline misses = late completions + dropped, rejected or failed requests that had a deadline;
- scheduler overhead = real wall time of each `choose()` call.

**Conservation** (`arrivals = completed + rejected + dropped + failed + pending`, each request id exactly once, monotonic timestamps) is asserted at the end of **every** run.

**Outputs** (`results/scheduling/<name>/`):
- `curves.csv`: one row per policy × offered load × seed;
- `curves.png`;
- `run_metadata.json`: cost source, measured or synthetic, simplifications;
- `requests.csv`: one row per request in the shared trace-contract format. It is ignored by Git; regenerate it with the command above.

## Results (2026-11-29; median over 3 Poisson seeds, 10 s window, SLO 50 ms)

**Measured** service times: YOLO26n, PyTorch FP32 on a MacBook Air M2 (MPS), 2,700 frames of `infer_ms + post_ms`, pre-processing 1.4 ms (median). Batch 1 only, since no batch costs are measured.

| Offered req/s | FIFO goodput | FIFO p95 (ms) | EDF goodput | EDF p95 (ms) | EDF dropped |
|---|---|---|---|---|---|
| 40 | 36.4 | 52 | 37.0 | 46 | 4 |
| 60 | 41.3 | 97 | 49.6 | 58 | 29 |
| 80 | 7.3 | 480 | 48.3 | 63 | 122 |
| 100 | 2.5 | 529 | 39.6 | 65 | 269 |

Capacity is about 73 req/s. Past about 60 req/s, FIFO's queue grows until nearly every request is late. EDF, by dropping requests that are already late, keeps latency bounded and goodput near 50 req/s.

**Synthetic batching** (costs 13/17/21/25 ms for batch 1–4, **not measured**): `batch4-wait10` serves up to about 120 req/s at 11 % misses, where FIFO saturates at 77. This only shows that the code works. Whether batching helps on the laptop depends on **measured** batch costs from the GPU owner.

Scheduler overhead per decision is about 0.4–1.6 µs (Python, on the Mac).

## Needed from the GPU owner

- Per-stage request traces on the laptop GPU, in the shared contract format: CUDA-event durations as separate fields, plus `batch_id` and `batch_size`.
- Measured costs for batches of 1, 2, 4 and 8 for each engine.
- Then: `--trace-dir`, or a `CostTable(..., measured=True)` built from those files.
