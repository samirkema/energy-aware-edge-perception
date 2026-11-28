"""Scheduler and replay tests. Run: python3 -m pytest scheduling/tests -q"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scheduling.core import (EDF, FIFO, STATUSES, CostTable, FixedBatch, Limits, Request,  # noqa: E402
                             TraceCost, simulate)
from scheduling.replay import burst, periodic, poisson  # noqa: E402

ONE = CostTable({1: 10.0}, 'test', measured=False)


def run(reqs, policy=None, cost=ONE, window=1000.0, **kw):
    limits = kw.pop('limits', Limits())
    return simulate(reqs, policy or FIFO(), cost, limits, window_ms=window, **kw)


def statuses(res):
    return {r.request_id: r.status for r in res.records}


def test_empty_input():
    res = run([])
    assert res.records == [] and res.counts() == {s: 0 for s in STATUSES}
    assert math.isnan(res.metrics()['latency_p95_ms'])


def test_fifo_serves_in_arrival_order_with_stable_ties():
    reqs = [Request(3, 0.0), Request(1, 0.0), Request(2, 5.0)]
    res = run(reqs)
    order = sorted(res.records, key=lambda r: r.submit_ms)
    assert [r.request_id for r in order] == [1, 3, 2]  # tie at t=0 broken by request id
    assert [r.complete_ms for r in order] == [10.0, 20.0, 30.0]


def test_edf_prefers_earliest_deadline_and_none_last():
    reqs = [Request(0, 0.0, None), Request(1, 0.0, 100.0), Request(2, 0.0, 50.0)]
    res = run(reqs, EDF())
    order = [r.request_id for r in sorted(res.records, key=lambda r: r.submit_ms)]
    assert order == [2, 1, 0]


def test_burst_with_full_queue_rejects_and_logs():
    res = run(burst(10), limits=Limits(queue_capacity=4))
    c = res.counts()
    assert c['rejected'] == 6 and c['completed'] == 4
    assert all(r.reason == 'queue full' for r in res.records if r.status == 'rejected')


def test_expired_deadline_is_dropped_by_edf_and_counted_as_miss():
    reqs = [Request(0, 0.0, 100.0), Request(1, 0.0, 5.0), Request(2, 0.0, 8.0)]
    # request 1 (deadline 5) starts first and finishes late at 10; request 2's deadline (8)
    # has passed when the accelerator frees up at 10, so it is dropped, then 0 runs
    res = run(reqs, EDF(), limits=Limits(drop_expired=True))
    s = statuses(res)
    assert s == {0: 'completed', 1: 'completed', 2: 'dropped'}
    m = res.metrics()
    assert m['deadline_misses'] == 2  # 1 late + 1 dropped
    assert m['goodput_rps'] == pytest.approx(1 / 1.0)  # only request 0 on time, 1 s window


def test_fixed_batch_waits_then_runs_final_partial_batch():
    table = CostTable({1: 10.0, 2: 14.0, 3: 17.0, 4: 20.0}, 'synthetic', measured=False)
    reqs = [Request(i, float(i), None) for i in range(6)]
    res = run(reqs, FixedBatch(4), table, limits=Limits(max_batch=4))
    sizes = sorted({(r.batch_id, r.batch_size) for r in res.records})
    assert sizes == [(1, 4), (2, 2)]  # final partial batch once input is done
    assert res.counts()['completed'] == 6


def test_fixed_batch_max_wait_releases_partial_batch():
    table = CostTable({1: 10.0, 2: 14.0, 4: 20.0}, 'synthetic', measured=False)
    reqs = [Request(0, 0.0), Request(1, 1.0), Request(2, 500.0)]
    res = run(reqs, FixedBatch(4, max_wait_ms=20), table, limits=Limits(max_batch=4))
    first = [r for r in res.records if r.batch_id == 1]
    assert {r.request_id for r in first} == {0, 1} and first[0].submit_ms == pytest.approx(20.0)


def test_batch_cost_is_never_extrapolated():
    with pytest.raises(KeyError, match='not extrapolated'):
        run([Request(i, 0.0) for i in range(3)], FixedBatch(3), ONE, limits=Limits(max_batch=3))
    with pytest.raises(KeyError, match='batch-1 trace'):
        run([Request(i, 0.0) for i in range(2)], FixedBatch(2), TraceCost([5.0], 't'), limits=Limits(max_batch=2))


def test_failure_propagates_to_whole_batch():
    table = CostTable({2: 14.0}, 'synthetic', measured=False)
    res = run([Request(0, 0.0), Request(1, 0.0)], FixedBatch(2), table, limits=Limits(max_batch=2),
              fail=lambda ids: 'executor error' if 0 in ids else None)
    assert all(r.status == 'failed' and r.reason == 'executor error' for r in res.records)


def test_window_end_censors_unfinished_requests_unless_drained():
    reqs = [Request(i, 0.0) for i in range(5)]  # 50 ms of work
    cut = run(reqs, window=25.0)
    assert cut.counts() == dict(completed=2, rejected=0, dropped=0, failed=0, pending=3)
    drained = run(reqs, window=25.0, drain=True)
    assert drained.counts()['completed'] == 5


def test_preprocessing_workers_and_timestamps():
    reqs = [Request(i, 0.0) for i in range(4)]
    res = run(reqs, pre_ms=6.0, pre_workers=2)
    r = {x.request_id: x for x in res.records}
    assert (r[0].pre_end_ms, r[1].pre_end_ms, r[2].pre_end_ms) == (6.0, 6.0, 12.0)
    for x in res.records:
        assert x.arrival_ms <= x.pre_start_ms <= x.pre_end_ms <= x.submit_ms <= x.complete_ms


def test_exactly_once_accounting_under_load():
    for pol, lim, cost in ((FIFO(), Limits(queue_capacity=8), ONE),
                           (EDF(), Limits(queue_capacity=8, drop_expired=True), ONE),
                           (FixedBatch(4, 5.0), Limits(queue_capacity=8, max_batch=4),
                            CostTable({1: 10.0, 2: 13.0, 3: 16.0, 4: 19.0}, 's', False))):
        reqs = poisson(150, 2000, slo_ms=40, seed=3)
        res = simulate(reqs, pol, cost, lim, window_ms=2000)
        c = res.counts()
        assert sum(c.values()) == len(reqs)
        assert len({r.request_id for r in res.records}) == len(reqs)


def test_generators_are_deterministic():
    assert poisson(50, 1000, seed=7) == poisson(50, 1000, seed=7)
    p = periodic(30, 1000, slo_ms=50)
    assert len(p) == 30 and p[1].arrival_ms == pytest.approx(1000 / 30) and p[0].deadline_ms == 50


def test_overhead_is_recorded():
    res = run([Request(i, float(i)) for i in range(3)])
    assert len(res.scheduler_overhead_us) >= 3 and res.metrics()['scheduler_overhead_median_us'] >= 0
