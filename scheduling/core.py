"""Baseline request schedulers and a discrete-event replay (CPU only, no GPU, no threads).

Model (every simplification is listed in scheduling/README.md):
  arrival -> admission into a bounded queue (else REJECTED)
          -> pre-processing on `pre_workers` parallel CPU workers (fixed or traced cost)
          -> ready queue -> the policy picks a batch whenever the single accelerator is idle
          -> accelerator busy for cost(batch) ms (one resource; no overlap between batches)
          -> COMPLETED (or FAILED if the executor raises for that batch)
  EDF may DROP a request whose deadline has passed before it starts.
  Requests still in the system at the end of the observation window are PENDING
  (censored) unless drain=True.

Every request ends in exactly one status, and the conservation law
  arrivals = completed + rejected + dropped + failed + pending
is checked at the end of every run.
"""
from __future__ import annotations


import heapq
import math
import time
from dataclasses import dataclass, field, asdict

STATUSES = ('completed', 'rejected', 'dropped', 'failed', 'pending')


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival_ms: float
    deadline_ms: float | None = None
    sample_id: str = ''
    workload: str = ''


@dataclass
class Limits:
    queue_capacity: int = 64       # requests admitted but not started on the accelerator
    max_batch: int = 1
    drop_expired: bool = False     # drop (instead of run) requests whose deadline passed


@dataclass
class Record:
    """One row of the shared trace contract (host times in ms, run-relative)."""
    experiment_id: str
    run_id: str
    request_id: int
    workload: str
    sample_id: str
    config_id: str
    arrival_ms: float
    deadline_ms: float | None
    pre_start_ms: float | None = None
    pre_end_ms: float | None = None
    submit_ms: float | None = None
    complete_ms: float | None = None
    status: str = 'pending'
    reason: str = ''
    batch_id: int | None = None
    batch_size: int | None = None


# ----------------------------------------------------------------------------- policies
class Policy:
    """choose(ready, now_ms, limits, input_done) -> request ids to start now, in order.

    `ready` is the list of ready requests in arrival order. Returning [] means wait.
    Tie-breaking is deterministic: arrival time, then request id.
    """
    name = 'policy'

    def choose(self, ready, now_ms, limits, input_done):
        raise NotImplementedError

    def wake_at(self, ready, now_ms, limits):
        """Time at which a waiting policy wants to be asked again (None: only on events)."""
        return None


class FIFO(Policy):
    name = 'fifo'

    def choose(self, ready, now_ms, limits, input_done):
        order = sorted(ready, key=lambda r: (r.arrival_ms, r.request_id))
        return [r.request_id for r in order[:limits.max_batch]]


class EDF(Policy):
    """Earliest deadline first; requests without a deadline go last."""
    name = 'edf'

    def choose(self, ready, now_ms, limits, input_done):
        order = sorted(ready, key=lambda r: (math.inf if r.deadline_ms is None else r.deadline_ms,
                                             r.arrival_ms, r.request_id))
        return [r.request_id for r in order[:limits.max_batch]]


class FixedBatch(Policy):
    """FIFO batches of exactly `size`; a partial batch starts when the oldest ready request
    has waited `max_wait_ms`, or when no more input will arrive (final partial batch)."""

    def __init__(self, size, max_wait_ms=math.inf):
        if size < 1:
            raise ValueError('batch size must be >= 1')
        self.size, self.max_wait_ms = size, max_wait_ms
        self.name = f'batch{size}' + ('' if math.isinf(max_wait_ms) else f'-wait{max_wait_ms:g}')

    def choose(self, ready, now_ms, limits, input_done):
        size = min(self.size, limits.max_batch)
        order = sorted(ready, key=lambda r: (r.arrival_ms, r.request_id))
        if len(order) >= size or (order and (input_done or now_ms - order[0].ready_ms >= self.max_wait_ms)):
            return [r.request_id for r in order[:size]]
        return []

    def wake_at(self, ready, now_ms, limits):
        if ready and not math.isinf(self.max_wait_ms):
            return min(r.ready_ms for r in ready) + self.max_wait_ms
        return None


# ---------------------------------------------------------------------------- executors
class CostTable:
    """Accelerator time per batch size, from measurements or explicitly synthetic.

    No extrapolation: a batch size absent from the table raises, because batch cost is not
    batch-1 cost divided by the batch size.
    """

    def __init__(self, ms_by_batch: dict[int, float], source: str, measured: bool):
        if not ms_by_batch or any(v <= 0 for v in ms_by_batch.values()):
            raise ValueError('cost table needs positive costs')
        self.ms_by_batch, self.source, self.measured = dict(ms_by_batch), source, measured

    def __call__(self, batch):
        n = len(batch)
        if n not in self.ms_by_batch:
            raise KeyError(f'no {"measured" if self.measured else "synthetic"} cost for batch size {n} '
                           f'({self.source}); batch costs are not extrapolated')
        return self.ms_by_batch[n]


class TraceCost:
    """Replays a sequence of measured batch-1 service times (ms), cycling in order."""

    def __init__(self, samples_ms, source):
        if not len(samples_ms):
            raise ValueError('empty service-time trace')
        self.samples, self.source, self.measured, self.i = list(samples_ms), source, True, 0

    def __call__(self, batch):
        if len(batch) != 1:
            raise KeyError('a batch-1 trace cannot price a batch of size %d' % len(batch))
        v = self.samples[self.i % len(self.samples)]
        self.i += 1
        return v


# ---------------------------------------------------------------------------- simulator
@dataclass(order=True)
class _Event:
    t: float
    kind_rank: int
    seq: int
    kind: str = field(compare=False)
    payload: object = field(compare=False, default=None)


@dataclass
class _Ready:
    request_id: int
    arrival_ms: float
    deadline_ms: float | None
    ready_ms: float


@dataclass
class RunResult:
    records: list
    window_ms: float
    policy: str
    scheduler_overhead_us: list
    cost_source: str
    cost_measured: bool

    def counts(self):
        c = {s: 0 for s in STATUSES}
        for r in self.records:
            c[r.status] += 1
        return c

    def metrics(self):
        recs = self.records
        done = [r for r in recs if r.status == 'completed']
        lat = sorted(r.complete_ms - r.arrival_ms for r in done)
        on_time = [r for r in done if r.deadline_ms is None or r.complete_ms <= r.deadline_ms]
        late = len(done) - len(on_time)
        c = self.counts()
        window_s = self.window_ms / 1000

        def pct(q):
            if not lat:
                return math.nan
            k = (len(lat) - 1) * q / 100
            lo, hi = math.floor(k), math.ceil(k)
            return lat[lo] + (lat[hi] - lat[lo]) * (k - lo)
        with_deadline = [r for r in recs if r.deadline_ms is not None]
        missed = late + sum(1 for r in with_deadline if r.status in ('dropped', 'rejected', 'failed'))
        ov = sorted(self.scheduler_overhead_us)
        return dict(policy=self.policy, arrivals=len(recs), **c,
                    throughput_rps=len(done) / window_s, goodput_rps=len(on_time) / window_s,
                    latency_median_ms=pct(50), latency_p95_ms=pct(95), latency_p99_ms=pct(99),
                    deadline_misses=missed,
                    deadline_miss_rate=missed / len(with_deadline) if with_deadline else math.nan,
                    mean_batch=(sum(r.batch_size for r in done) / len(done)) if done else math.nan,
                    scheduler_overhead_median_us=ov[len(ov) // 2] if ov else math.nan,
                    cost_source=self.cost_source, cost_measured=self.cost_measured)


def check_conservation(result: RunResult):
    c = result.counts()
    ids = [r.request_id for r in result.records]
    if len(ids) != len(set(ids)):
        raise AssertionError('a request id appears twice')
    if sum(c.values()) != len(result.records):
        raise AssertionError(f'conservation violated: {c} vs {len(result.records)} arrivals')
    for r in result.records:
        if r.status == 'completed' and (r.complete_ms is None or r.submit_ms is None):
            raise AssertionError(f'request {r.request_id} completed without timestamps')
        if r.status == 'completed' and not (r.arrival_ms <= r.submit_ms <= r.complete_ms):
            raise AssertionError(f'request {r.request_id} has non-monotonic timestamps')


def simulate(requests, policy: Policy, cost, limits: Limits, *, window_ms: float,
             pre_ms=0.0, pre_workers=1, drain=False, experiment_id='exp', run_id='run',
             config_id='', fail=None) -> RunResult:
    """Discrete-event replay. `cost(batch_of_request_ids) -> ms`; `fail(batch) -> reason|None`
    injects executor failures. Arrivals after window_ms are ignored (not offered)."""
    reqs = sorted((r for r in requests if r.arrival_ms < window_ms),
                  key=lambda r: (r.arrival_ms, r.request_id))
    recs = {r.request_id: Record(experiment_id, run_id, r.request_id, r.workload, r.sample_id, config_id,
                                 r.arrival_ms, r.deadline_ms) for r in reqs}
    if len(recs) != len(reqs):
        raise ValueError('duplicate request ids')
    events, seq = [], 0

    def push(t, kind, payload=None):
        nonlocal seq
        rank = {'complete': 0, 'pre_done': 1, 'arrival': 2, 'wake': 3}[kind]
        heapq.heappush(events, _Event(t, rank, seq, kind, payload))
        seq += 1
    for r in reqs:
        push(r.arrival_ms, 'arrival', r)
    pre_free = [0.0] * pre_workers           # time each pre-processing worker becomes free
    in_system = 0                            # admitted, not yet started on the accelerator
    ready: list[_Ready] = []
    busy_until, batch_id = None, 0
    remaining_arrivals = len(reqs)
    overhead = []
    horizon = math.inf if drain else window_ms

    def dispatch(now):
        nonlocal busy_until, batch_id, in_system
        while busy_until is None and ready:
            if limits.drop_expired:
                for x in [x for x in ready if x.deadline_ms is not None and x.deadline_ms <= now]:
                    ready.remove(x)
                    in_system -= 1
                    recs[x.request_id].status, recs[x.request_id].reason = 'dropped', 'deadline passed before start'
                if not ready:
                    return
            t0 = time.perf_counter()
            ids = policy.choose(list(ready), now, limits, input_done=remaining_arrivals == 0)
            overhead.append((time.perf_counter() - t0) * 1e6)
            if not ids:
                w = policy.wake_at(ready, now, limits)
                if w is not None and w > now:
                    push(w, 'wake')
                return
            chosen = {x.request_id for x in ready}
            if len(ids) > limits.max_batch or len(set(ids)) != len(ids) or not set(ids) <= chosen:
                raise ValueError(f'{policy.name} returned an invalid batch {ids}')
            for i in ids:
                ready[:] = [x for x in ready if x.request_id != i]
            in_system -= len(ids)
            reason = fail(ids) if fail else None
            ms = cost(ids)
            batch_id += 1
            for i in ids:
                r = recs[i]
                r.submit_ms, r.batch_id, r.batch_size = now, batch_id, len(ids)
            busy_until = now + ms
            push(busy_until, 'complete', (ids, reason))

    def handle(ev):
        nonlocal remaining_arrivals, in_system, busy_until
        now = ev.t
        if ev.kind == 'arrival':
            r = ev.payload
            remaining_arrivals -= 1
            if in_system >= limits.queue_capacity:
                recs[r.request_id].status, recs[r.request_id].reason = 'rejected', 'queue full'
            else:
                in_system += 1
                k = min(range(pre_workers), key=lambda j: (pre_free[j], j))
                start = max(now, pre_free[k])
                pre_free[k] = start + pre_ms
                recs[r.request_id].pre_start_ms, recs[r.request_id].pre_end_ms = start, start + pre_ms
                push(start + pre_ms, 'pre_done', r)
        elif ev.kind == 'pre_done':
            r = ev.payload
            ready.append(_Ready(r.request_id, r.arrival_ms, r.deadline_ms, now))
        elif ev.kind == 'complete':
            ids, reason = ev.payload
            for i in ids:
                rec = recs[i]
                rec.complete_ms = now
                rec.status, rec.reason = ('failed', reason) if reason else ('completed', '')
            busy_until = None

    # Handle every event of one instant (including zero-cost pre-processing it triggers)
    # before the policy decides, so simultaneous arrivals are seen together.
    while events and events[0].t < horizon:
        now = events[0].t
        while events and events[0].t == now:
            handle(heapq.heappop(events))
        dispatch(now)
    result = RunResult([recs[r.request_id] for r in reqs], window_ms if not drain else max(
        [window_ms] + [r.complete_ms for r in recs.values() if r.complete_ms is not None]),
        policy.name, overhead, getattr(cost, 'source', 'callable'), getattr(cost, 'measured', False))
    for r in result.records:  # anything unfinished at the horizon is censored
        if r.status == 'completed' and r.complete_ms is not None and r.complete_ms > result.window_ms:
            r.status, r.reason = 'pending', 'censored at window end'
        if r.status == 'pending' and not r.reason:
            r.reason = 'censored at window end'
    check_conservation(result)
    return result


def records_as_dicts(result):
    return [asdict(r) for r in result.records]
