import unittest

from workflow.common import compare_clocks
from workflow.data import safe_member
from workflow.energy_check import summarize
from workflow.plots import aggregate


class ProtocolChecks(unittest.TestCase):
    def test_clock_disagreement_blocks_benchmark(self):
        r = compare_clocks({'perf': 0, 'utc': 100}, {'perf': 30, 'utc': 127.5})
        self.assertFalse(r['consistent'])

    def test_clock_agreement(self):
        self.assertTrue(compare_clocks({'perf': 1, 'utc': 100, 'raw': 8},
                                       {'perf': 31, 'utc': 130, 'raw': 38})['consistent'])

    def test_missing_energy_is_not_zero_or_averaged_away(self):
        result = aggregate([.1, .11, None, .12, .1])
        self.assertIsNone(result['mean'])
        self.assertEqual(result['valid_runs'], 4)

    def test_sd_uses_runs_not_frames(self):
        result = aggregate([1, 2, 3])
        self.assertEqual(result['mean'], 2)
        self.assertEqual(result['sd'], 1)

    def test_one_run_does_not_claim_zero_variation(self):
        self.assertIsNone(aggregate([3])['sd'])

    def test_reject_archive_traversal(self):
        for path in ('../escape', '/etc/passwd', 'C:/escape', 'val2017/../../escape', '..\\escape'):
            with self.assertRaises(ValueError):
                safe_member(path)
        self.assertEqual(str(safe_member('val2017/image.jpg')), 'val2017/image.jpg')

    def test_power_spike_invalidates_whole_integral(self):
        rows = [{'power_time_s': i, 'counter_time_s': i, 'power_W': w, 'counter_mJ': 10000*i}
                for i, w in enumerate([10, 7266, 10])]
        result = summarize(rows)
        self.assertIsNone(result['power_integral_J'])
        self.assertEqual(result['power_spike_samples'], 1)

    def test_energy_units(self):
        rows = [{'power_time_s': i, 'counter_time_s': i, 'power_W': 10, 'counter_mJ': 10000*i}
                for i in range(3)]
        result = summarize(rows)
        self.assertEqual(result['counter_J'], 20)
        self.assertEqual(result['power_integral_J'], 20)
        self.assertEqual(result['status'], 'INTERNAL_AGREEMENT_ONLY')


if __name__ == '__main__':
    unittest.main()
