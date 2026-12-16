"""CPU-only parsing checks for NVIDIA CLI evidence; no GPU access."""
import unittest
from check_f2g_energy_host import analyze_cli, FreshQueries


class NativeEnergyTests(unittest.TestCase):
    def test_fresh_query_releases_its_session_on_read_failure(self):
        class NV:
            def __init__(self):
                self.calls = []
            def call(self, name, *args):
                self.calls.append(name)
            def scalar(self, name, handle, kind):
                raise RuntimeError('query failed')
        nv = NV()
        with self.assertRaisesRegex(RuntimeError, 'query failed'):
            FreshQueries(nv, 0).nvmlDeviceGetPowerUsage(None)
        self.assertEqual(nv.calls, ['nvmlInit_v2', 'nvmlDeviceGetHandleByIndex_v2', 'nvmlShutdown'])

    def test_spaced_vendor_headers_and_impossible_power_are_preserved(self):
        data = ('timestamp, uuid, power.draw [W], power.draw.average [W], power.draw.instant [W]\n'
                'now, GPU-one, 11.1, 1.0, 11.1\n'
                'later, GPU-one, 1682139.38, [N/A], 1682139.38\n')
        result = analyze_cli(data)
        self.assertEqual(result['samples'], 2)
        self.assertEqual(result['uuids'], ['GPU-one'])
        self.assertEqual(result['fields']['power.draw [W]']['maximum'], 1682139.38)
        self.assertEqual(result['fields']['power.draw.average [W]']['missing'], 1)
        self.assertEqual(result['status'], 'REVIEW')

    def test_zero_nonfinite_and_empty_inputs_are_not_accepted(self):
        self.assertEqual(analyze_cli('')['status'], 'REVIEW')
        result = analyze_cli('power.draw [W], power.draw.average [W], power.draw.instant [W]\n0,nan,inf\n')
        self.assertEqual(result['fields']['power.draw [W]']['nonpositive'], 1)
        self.assertEqual(result['fields']['power.draw.instant [W]']['valid_numeric'], 0)
        self.assertEqual(result['status'], 'REVIEW')

    def test_plausible_readings_do_not_claim_calibration(self):
        result = analyze_cli('power.draw [W], power.draw.average [W], power.draw.instant [W]\n12,12,13\n')
        self.assertEqual(result['status'], 'NO_GROSS_SPIKES_OBSERVED_NOT_CALIBRATED')


if __name__ == '__main__':
    unittest.main(verbosity=2)
