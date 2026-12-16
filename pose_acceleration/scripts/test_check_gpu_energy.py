"""CPU checks for the energy diagnostic's unit conversion and failure handling."""
import unittest

from check_gpu_energy import summarize


def trace(power, counter):
    return [{'power_time_s': i, 'counter_time_s': i, 'power_W': p, 'counter_mJ': e}
            for i, (p, e) in enumerate(zip(power, counter))]


class EnergyChecks(unittest.TestCase):
    def test_known_constant_power_and_millijoule_counter(self):
        result = summarize(trace([10]*6, [100000 + 10000*i for i in range(6)]))
        self.assertEqual(result['power_integral_J'], 50)
        self.assertEqual(result['counter_J'], 50)
        self.assertEqual(result['counter_to_power_ratio'], 1)
        self.assertEqual(result['status'], 'INTERNAL_AGREEMENT_ONLY')

    def test_irregular_timestamps_and_ramp_power(self):
        samples = trace([10, 20, 40], [0, 15000, 75000])
        samples[-1]['power_time_s'] = samples[-1]['counter_time_s'] = 3
        result = summarize(samples, max_gap_s=3)
        self.assertEqual(result['power_integral_J'], 75)
        self.assertEqual(result['status'], 'INTERNAL_AGREEMENT_ONLY')

    def test_oversized_counter_flagged(self):
        result = summarize(trace([10, 10], [10000, 1010000]))
        self.assertEqual(result['counter_to_power_ratio'], 100)
        self.assertEqual(result['status'], 'REVIEW')

    def test_missing_power_not_bridged_or_zero_filled(self):
        result = summarize(trace([10, None, 10], [0, 10000, 20000]))
        self.assertIsNone(result['power_integral_J'])
        self.assertEqual(result['status'], 'REVIEW')

    def test_counter_reset_not_silently_wrapped(self):
        result = summarize(trace([10]*3, [100000, 0, 110000]))
        self.assertEqual(result['counter_decreases'], 1)
        self.assertIsNone(result['counter_J'])
        self.assertEqual(result['status'], 'REVIEW')

    def test_extreme_power_spike_rejects_phase_without_clipping(self):
        result = summarize(trace([10, 7266.322, 10], [0, 10000, 20000]))
        self.assertEqual(result['power_spike_samples'], 1)
        self.assertAlmostEqual(result['power_integral_raw_J'], 7276.322)
        self.assertIsNone(result['power_integral_J'])
        self.assertIsNone(result['counter_to_power_ratio'])
        self.assertEqual(result['status'], 'REVIEW')

    def test_slow_query_is_reported_even_if_energies_agree(self):
        samples = trace([10, 10], [0, 10000])
        samples[0]['power_query_ms'] = 614
        result = summarize(samples)
        self.assertEqual(result['counter_to_power_ratio'], 1)
        self.assertEqual(result['status'], 'REVIEW')


if __name__ == '__main__':
    unittest.main()
