import unittest

from f2g_batch_perf import (configurations, distinct_capacities, round_schedule, clock_agreement,
                            summarize, summary_lines, describe)


def records(counts=(4, 6)):
    return [dict(frame=f'frame-{f}', object_id=str(i), mask_id=i) for f, n in enumerate(counts) for i in range(n)]


class BatchPerfTests(unittest.TestCase):
    def test_configurations_require_capacity1_and_limit_batch1_engine(self):
        configs = configurations(['original', 'both-b1'], [1, 2, 4])
        self.assertEqual(configs, [('original', 1), ('original', 2), ('original', 4), ('both-b1', 1)])
        for variants, capacities in ((['original'], [2, 4]), (['nope'], [1]), (['moe', 'moe'], [1]),
                                     (['moe'], [1, 1]), (['moe'], [0, 1]), ([], [1])):
            with self.assertRaises(ValueError):
                configurations(variants, capacities)

    def test_identical_whole_frame_plans_are_aliased(self):
        kept, aliases = distinct_capacities(records(), [1, 2, 4, 8, 16])
        self.assertEqual(kept, [1, 2, 4, 8])
        self.assertEqual(aliases, {16: 8})

    def test_round_schedule_balances_variant_position_and_capacity_direction(self):
        configs = configurations(['original', 'moe', 'both', 'both-b1'], [1, 2, 4, 8])
        first_positions = set()
        for r in range(4):
            schedule = round_schedule(configs, r)
            first_positions.add(schedule[0][0])
            self.assertEqual(sorted((v, c) for v, caps in schedule for c in caps), sorted(configs))
            caps = dict(schedule)['original']
            self.assertEqual(caps, [1, 2, 4, 8] if r % 2 == 0 else [8, 4, 2, 1])
            self.assertEqual(dict(schedule)['both-b1'], [1])
        self.assertEqual(first_positions, {'original', 'moe', 'both', 'both-b1'})

    def test_clock_agreement(self):
        self.assertEqual(clock_agreement(10.0, 10.01, 10.0)['status'], 'OK')
        self.assertEqual(clock_agreement(12.5, 300.0, 12.5)['status'], 'REVIEW')
        self.assertEqual(clock_agreement(10.0, 10.0, 11.0)['status'], 'REVIEW')
        self.assertEqual(clock_agreement(10.0, 10.0, None)['status'], 'OK')

    def test_summary_uses_same_round_paired_throughput_ratios(self):
        passes, frames, objects = [], [], []
        rates = {('original', 1): [8.0, 10.0], ('original', 4): [12.0, 20.0], ('moe', 1): [9.0, 11.0]}
        for (variant, capacity), values in rates.items():
            for r, rate in enumerate(values, 1):
                passes.append(dict(round=r, variant=variant, capacity=capacity, objects_per_s=rate,
                                   frames_per_s=rate / 5, amortized_ms_per_object=1000 / rate,
                                   actual_batch_sizes={str(capacity): 1}, calls_per_sweep=1,
                                   peak_allocated_MiB=100.0 * capacity, device_used_MiB_sample=500.0,
                                   clocks=dict(status='OK' if r == 1 else 'REVIEW')))
                frames.append(dict(round=r, variant=variant, capacity=capacity, frame_ms=50.0 * r,
                                   prep_ms=10.0, gpu_host_ms=40.0, cuda_ms=35.0))
                objects.append(dict(round=r, variant=variant, capacity=capacity, completion_ms=30.0))
        result = summarize(passes, frames, objects)
        c4 = result['original/capacity-4']
        # Ratios 12/8=1.5 and 20/10=2.0, median 1.75 (not 16/9 from pooled means).
        self.assertAlmostEqual(c4['throughput_speedup_vs_own_capacity1']['median'], 1.75)
        self.assertAlmostEqual(result['moe/capacity-1']['throughput_speedup_vs_original_capacity1']['median'],
                               (9 / 8 + 11 / 10) / 2)
        self.assertEqual(c4['clock_flags'], 1)
        self.assertEqual(c4['frame_latency_ms']['count'], 2)
        self.assertEqual(c4['peak_torch_allocated_MiB'], 400.0)
        self.assertTrue(any('original/capacity-4' in line for line in summary_lines(result)))

    def test_describe(self):
        self.assertIsNone(describe([]))
        d = describe([1.0, 2.0, 3.0, 4.0])
        self.assertEqual((d['mean'], d['p50'], d['max'], d['count']), (2.5, 2.5, 4.0, 4))
        self.assertAlmostEqual(d['p95'], 3.85)


class FramePlanTests(unittest.TestCase):
    def test_frame_chunks_cover_each_object_once_in_frame_order(self):
        try:
            from benchmark_f2g_frame_batching import frame_chunks
        except ImportError as exc:  # numpy-only import chain; skip if unavailable
            self.skipTest(str(exc))
        recs = records()
        for capacity in (1, 2, 4, 8):
            plan = frame_chunks(recs, capacity)
            self.assertEqual([frame for frame, _, _ in plan], ['frame-0', 'frame-1'])
            self.assertEqual(sorted(i for _, indices, _ in plan for i in indices), list(range(10)))
            for frame, indices, chunks in plan:
                self.assertEqual(indices, [i for c in chunks for i in c])
                self.assertTrue(all(len(c) <= capacity for c in chunks))
                self.assertTrue(all(recs[i]['frame'] == frame for i in indices))


if __name__ == '__main__':
    unittest.main(verbosity=2)
