from concurrent.futures import ThreadPoolExecutor
import time
import unittest

from f2g_camera_rate import run_paced, pass_metrics, summarize, summary_lines

PREP_S, GPU_S = 0.02, 0.04  # fake system: GPU-bound at 25 frames/s; with prefetch also 25 fps


def prepare(indices):
    start = time.perf_counter()
    time.sleep(PREP_S)
    return [i * 10 for i in indices], start, time.perf_counter()


def gpu(indices, chunks, observations):
    assert observations == [i * 10 for i in indices]
    time.sleep(GPU_S)
    return {i: time.perf_counter() for i in indices}


def frames(n=20):
    return [(f'f{k}', [2 * k, 2 * k + 1], [[2 * k, 2 * k + 1]]) for k in range(n)]


class PacingTests(unittest.TestCase):
    def check_order(self, records, n):
        self.assertEqual([r['frame'] for r in records], [f'f{k}' for k in range(n)])
        for r in records:
            self.assertGreaterEqual(r['prep_start'], r['arrival'] - 1e-3)  # never starts before it arrives
            self.assertGreaterEqual(r['done'], r['gpu_start'])

    def test_below_capacity_keeps_up_with_low_latency(self):
        for executor in (None, ThreadPoolExecutor(1)):
            records = run_paced(frames(), 10.0, prepare, gpu, executor=executor, depth=1, timeout=5)
            self.check_order(records, 20)
            metrics, latency = pass_metrics(records, 10.0)
            self.assertTrue(metrics['keeps_up'])
            self.assertLess(metrics['latency_p95_ms'], 120)  # ~prep + GPU, no backlog
            if executor:
                executor.shutdown()

    def test_above_sequential_capacity_backlog_grows_but_prefetch_keeps_up(self):
        # Sequential capacity 1/(0.02+0.04) = 16.7 fps < 20 fps offered; prefetch capacity 25 fps.
        seq, _ = pass_metrics(run_paced(frames(40), 20.0, prepare, gpu), 20.0)
        with ThreadPoolExecutor(1) as pool:
            pre, _ = pass_metrics(run_paced(frames(40), 20.0, prepare, gpu, executor=pool, depth=1, timeout=5), 20.0)
        self.assertFalse(seq['keeps_up'])
        self.assertGreater(seq['latency_growth_ms'], 100)
        self.assertTrue(pre['keeps_up'])

    def test_depth_bounds_frames_waiting_for_gpu(self):
        with ThreadPoolExecutor(2) as pool:
            records = run_paced(frames(30), 100.0, prepare, gpu, executor=pool, depth=1, timeout=5)
        # With depth 1, a frame's preparation is submitted only after the previous frame reached the GPU.
        for prev, cur in zip(records, records[1:]):
            self.assertGreaterEqual(cur['submitted'], prev['gpu_start'] - 1e-3)

    def test_feeder_error_surfaces(self):
        def broken(indices):
            raise ValueError('boom')
        with ThreadPoolExecutor(1) as pool:
            with self.assertRaises(ValueError):
                run_paced(frames(3), 50.0, broken, gpu, executor=pool, depth=1, timeout=5)

    def test_frame_mix_is_not_backlog(self):
        # Two sweeps of 4 frames: slow frames at the end of each sweep, no backlog.
        lat = [0.2, 0.2, 0.3, 0.3] * 2
        recs = [dict(arrival=float(k), prep_start=float(k), prep_end=k + .05, gpu_start=k + .05, done=k + lat[k],
                     indices=[k], completion={k: k + lat[k]}) for k in range(8)]
        self.assertGreater(pass_metrics(recs, 1.0)[0]['latency_growth_ms'], 50)   # quarter method is fooled
        same = pass_metrics(recs, 1.0, period=4)[0]
        self.assertAlmostEqual(same['latency_growth_ms'], 0.0, places=6)
        self.assertTrue(same['keeps_up'])

    def test_summary(self):
        passes, latencies = [], {}
        for r in (1, 2):
            records = run_paced(frames(8), 10.0, prepare, gpu)
            m, lat = pass_metrics(records, 10.0)
            passes.append(dict(round=r, condition='C5', clocks=dict(status='OK'), **m))
            latencies[(r, 'C5', 10.0)] = lat
        result = summarize(passes, latencies)
        self.assertEqual(result['C5@10fps']['latency_ms']['count'], 16)
        self.assertTrue(result['C5@10fps']['keeps_up_all_rounds'])
        self.assertTrue(any('C5@10fps' in line for line in summary_lines(result, {'C5': 'x'})))


if __name__ == '__main__':
    unittest.main(verbosity=2)
