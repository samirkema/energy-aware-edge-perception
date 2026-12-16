"""CPU-only tests for measurement boundaries, sensor errors and clock faults."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from f2g_energy import Recorder, integrate, summarize


def trace():
    rows = []
    for i in range(403):
        t = i / 10
        rows.append(dict(raw_s=t, perf_s=t, utc_s=1000+t, power_raw_s=t, counter_raw_s=t,
                         power_W=40., counter_mJ=40000*t, power_query_ms=.1, counter_query_ms=.1))
    return rows


def report(rows):
    return summarize(rows, dict(raw=.1, perf=.1, utc=1000.1),
                     dict(raw=40.1, perf=40.1, utc=1040.1), 400)


class EnergyTests(unittest.TestCase):
    def test_recorder_flushes_trace_and_brackets_workload(self):
        class NV:
            def nvmlDeviceGetPowerUsage(self, handle):
                return 40000
            def nvmlDeviceGetTotalEnergyConsumption(self, handle):
                return int(time.perf_counter() * 40000)
        with tempfile.TemporaryDirectory() as folder, patch('f2g_energy.raw_time', time.perf_counter):
            path = Path(folder) / 'trace.csv'
            with Recorder(NV(), None, path, period=.001) as recorder:
                start = time.perf_counter()
                time.sleep(.015)
                end = time.perf_counter()
            self.assertLess(recorder.rows[0]['power_raw_s'], start)
            self.assertGreater(recorder.rows[-1]['power_raw_s'], end)
            self.assertEqual(len(path.read_text(encoding='utf-8').splitlines()), len(recorder.rows)+1)
            integral, _ = integrate(recorder.rows, 'power', 'power_W', start, end)
            self.assertAlmostEqual(integral, 40*(end-start))

    def test_known_energy_and_counter_on_identical_workload_window(self):
        result = report(trace())
        self.assertEqual(result['status'], 'INTERNAL_AGREEMENT_ONLY')
        self.assertAlmostEqual(result['power_integral_J'], 1600)
        self.assertAlmostEqual(result['counter_J'], 1600)
        self.assertAlmostEqual(result['accepted_J_per_object'], 4)

    def test_linear_interpolation_clips_boundaries_without_extrapolation(self):
        rows = [dict(power_raw_s=t, power_W=2*t+10) for t in (0., 1., 3.)]
        integral, _ = integrate(rows, 'power', 'power_W', .5, 2.5)
        self.assertAlmostEqual(integral, 26)
        with self.assertRaises(ValueError):
            integrate(rows, 'power', 'power_W', -.1, 2)

    def test_laptop_counter_disagreement_withholds_accepted_energy(self):
        rows = trace()
        for row in rows:
            row['counter_mJ'] *= 3.85
        result = report(rows)
        self.assertEqual(result['status'], 'REVIEW')
        self.assertIsNone(result['accepted_J_per_object'])
        self.assertAlmostEqual(result['diagnostic_J_per_object'], 4)

    def test_missing_reset_spike_slow_query_and_gap_are_not_accepted(self):
        mutations = [lambda r: r[30].update(power_W=None),
                     lambda r: r[30].update(counter_mJ=0),
                     lambda r: r[30].update(power_W=1000),
                     lambda r: r[30].update(power_query_ms=101),
                     lambda r: r.__delitem__(slice(30, 50)),
                     lambda r: r[30].update(counter_mJ=None)]
        for mutate in mutations:
            rows = trace()
            mutate(rows)
            with self.subTest(mutation=mutate):
                self.assertIsNone(report(rows)['accepted_J_per_object'])

    def test_clock_jump_and_drift_are_not_accepted(self):
        rows = trace()
        for row in rows[100:200]:
            row['utc_s'] -= .05
        self.assertEqual(report(rows)['status'], 'REVIEW')
        result = summarize(trace(), dict(raw=.1, perf=.1, utc=1000.1),
                           dict(raw=40.1, perf=41.1, utc=1040.1), 400)
        self.assertEqual(result['status'], 'REVIEW')

    def test_no_fabricated_energy_for_missing_or_unbracketed_trace(self):
        result = report([])
        self.assertIsNone(result['diagnostic_J_per_object'])
        self.assertIsNone(result['accepted_J_per_object'])
        result = report(trace()[2:])
        self.assertIsNone(result['power_integral_J'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
