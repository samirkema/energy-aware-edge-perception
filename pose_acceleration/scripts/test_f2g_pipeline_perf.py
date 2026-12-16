from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, TimeoutError as FutureTimeout
import threading
import time
import unittest

from f2g_pipeline_perf import (parse_model, parse_pipeline, validate_plan, round_schedule, run_stream,
                               frame_row, summarize, summary_lines)

PREP_S = GPU_S = 0.03


def fake_prepare(indices):
    start = time.perf_counter()
    time.sleep(PREP_S)
    return [i * 10 for i in indices], start, time.perf_counter()


def slow_prepare(indices):
    time.sleep(1.0)
    return list(indices), 0.0, 0.0


def frames(n=10, size=2):
    return [(f'f{k}', list(range(k * size, k * size + size)), [list(range(k * size, k * size + size))]) for k in range(n)]


class Tracker:
    def __init__(self):
        self.order, self.lock = [], threading.Lock()

    def gpu(self, indices, chunks, observations):
        assert observations == [i * 10 for i in indices], 'observations misaligned with indices'
        self.order.append(indices[0])
        time.sleep(GPU_S)
        return {i: time.perf_counter() for i in indices}


class CountingExecutor(ThreadPoolExecutor):
    """Records the most frames submitted but not yet consumed."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.outstanding = self.max_outstanding = 0

    def submit(self, fn, *args):
        self.outstanding += 1
        self.max_outstanding = max(self.max_outstanding, self.outstanding)
        future = super().submit(fn, *args)
        original = future.result

        def result(timeout=None):
            value = original(timeout)
            self.outstanding -= 1
            return value
        future.result = result
        return future


class ParseTests(unittest.TestCase):
    def test_parse_and_validate(self):
        self.assertEqual(parse_model('both:8'), ('both', 8))
        self.assertEqual(parse_pipeline('process-2'), ('process', 2))
        self.assertEqual(parse_pipeline('sequential'), ('sequential', 0))
        for bad in ('both', 'nope:1', 'both-b1:2', 'both:0'):
            with self.assertRaises(ValueError):
                parse_model(bad)
        for bad in ('thread', 'thread-0', 'gpu-1'):
            with self.assertRaises(ValueError):
                parse_pipeline(bad)
        self.assertEqual(validate_plan(['both-b1:1', 'both:8'], ['sequential', 'thread-1']),
                         ([('both-b1', 1), ('both', 8)], ['sequential', 'thread-1']))
        with self.assertRaises(ValueError):
            validate_plan(['both:8'], ['thread-1'])  # sequential baseline required
        with self.assertRaises(ValueError):
            validate_plan(['both:8', 'both:8'], ['sequential'])

    def test_schedule_rotates_and_covers_everything(self):
        models, pipes = [('both-b1', 1), ('both', 8)], ['sequential', 'thread-1', 'process-1']
        firsts = set()
        for r in range(6):
            schedule = round_schedule(models, pipes, r)
            self.assertEqual(sorted(m for m, _ in schedule), sorted(models))
            for _, order in schedule:
                self.assertEqual(sorted(order), sorted(pipes))
                firsts.add(order[0])
        self.assertEqual(firsts, set(pipes))


class StreamTests(unittest.TestCase):
    def test_sequential_and_prefetch_keep_order_and_alignment(self):
        for executor in (None, ThreadPoolExecutor(1), ThreadPoolExecutor(2), ProcessPoolExecutor(2)):
            tracker = Tracker()
            records, start, end = run_stream(frames(), fake_prepare, tracker.gpu, executor=executor, depth=2)
            self.assertEqual(tracker.order, [k * 2 for k in range(10)])
            self.assertEqual([r['frame'] for r in records], [f'f{k}' for k in range(10)])
            self.assertTrue(all(r['observations'] is None for r in records))
            for r in records:
                row = frame_row(r)
                self.assertGreaterEqual(row['queue_ms'], -1.0)  # cross-process clocks, allow ~1 ms skew
                self.assertGreater(row['gpu_ms'], 0)
            if executor is not None:
                executor.shutdown()

    def test_prefetch_overlaps_cpu_and_gpu(self):
        seq, s0, s1 = run_stream(frames(), fake_prepare, Tracker().gpu)
        with ThreadPoolExecutor(1) as pool:
            pipe, p0, p1 = run_stream(frames(), fake_prepare, Tracker().gpu, executor=pool, depth=2)
        # 10 frames x (30 ms prep + 30 ms GPU): ~600 ms sequential vs ~330 ms overlapped.
        self.assertLess(p1 - p0, 0.8 * (s1 - s0))

    def test_depth_bounds_outstanding_frames(self):
        for depth in (1, 2, 3):
            pool = CountingExecutor(4)
            run_stream(frames(), fake_prepare, Tracker().gpu, executor=pool, depth=depth)
            pool.shutdown()
            self.assertEqual(pool.max_outstanding, depth)

    def test_stuck_worker_times_out_and_keep_observations(self):
        with ThreadPoolExecutor(1) as pool:
            with self.assertRaises(FutureTimeout):
                run_stream(frames(2), slow_prepare, lambda *a: {}, executor=pool, timeout=0.1)
        records, _, _ = run_stream(frames(2), fake_prepare, Tracker().gpu, keep_observations=True)
        self.assertEqual(records[1]['observations'], [20, 30])


class SummaryTests(unittest.TestCase):
    def test_paired_speedup_vs_sequential(self):
        passes, rows = [], []
        for r, (seq, pf) in enumerate(((10.0, 12.0), (10.0, 14.0)), 1):
            for pipeline, rate in (('sequential', seq), ('thread-1', pf)):
                passes.append(dict(round=r, model='both:8', pipeline=pipeline, objects_per_s=rate,
                                   amortized_ms_per_object=1000 / rate, peak_allocated_MiB=900.0,
                                   clocks=dict(status='OK')))
                rows.append(dict(model='both:8', pipeline=pipeline, frame_ms=100.0, prep_ms=20.0,
                                 queue_ms=5.0, gpu_ms=75.0))
        result = summarize(passes, rows)
        self.assertAlmostEqual(result['both:8/thread-1']['speedup_vs_sequential']['median'], 1.3)
        self.assertAlmostEqual(result['both:8/sequential']['speedup_vs_sequential']['median'], 1.0)
        self.assertTrue(any('both:8/thread-1' in line for line in summary_lines(result)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
