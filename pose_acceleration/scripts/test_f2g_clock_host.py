"""Synthetic clock-trace tests; these do not validate the actual machine clocks."""
import unittest
import io
import itertools
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import check_f2g_clock_host as host
from check_f2g_clock_host import analyze, PEER


def trace(scale=1, round_trip=0.0001):
    rows=[]
    for i in range(241):
        t=i*.25
        rows.append(dict(host_before_ns=int((100+t)*1e9),
                         host_after_ns=int((100+t+round_trip)*1e9),
                         clocks=dict(perf=int((500+t*scale)*1e9),
                                     raw=int((500+t)*1e9),utc=int((10000+t)*1e9))))
    return rows


class ClockTests(unittest.TestCase):
    def run_launcher(self, exit_code):
        class Process:
            def __init__(self, stdout='', code=0):
                self.stdout, self.stderr, self.stdin = io.StringIO(stdout), io.StringIO(), io.StringIO()
                self.returncode = code
                self.polls = 0
            def poll(self):
                self.polls += 1
                return self.returncode if self.polls >= 42 else None
            def wait(self, timeout=None):
                return self.returncode
        responses = [dict(ready=True, metadata={})]
        responses += [dict(id=i, clocks=dict(raw=int(i*.25e9), perf=int(i*.25e9), utc=int((1000+i*.25)*1e9)))
                      for i in range(50)]
        peer = Process('\n'.join(json.dumps(r) for r in responses) + '\n')
        worker = Process(code=exit_code)
        calls = []
        def popen(command, **kwargs):
            calls.append(command)
            if len(calls) == 1:
                return peer
            self.assertEqual(len(peer.stdin.getvalue().splitlines()), 1)
            return worker
        with tempfile.TemporaryDirectory() as folder:
            sequence = itertools.count()
            with patch.object(host, '__file__', str(Path(folder) / 'scripts' / 'host.py')), \
                 patch.object(host.platform, 'system', return_value='Windows'), \
                 patch.object(host.platform, 'platform', return_value='Windows-test'), \
                 patch.object(host.subprocess, 'Popen', side_effect=popen), \
                 patch.object(host.time, 'sleep'), \
                 patch.object(host.time, 'perf_counter_ns', side_effect=lambda: next(sequence)*125000000), \
                 patch('sys.argv', ['probe', '--run-script', '/mnt/c/path with spaces/run.sh']), \
                 patch('builtins.print'):
                if exit_code:
                    with self.assertRaises(SystemExit):
                        host.main()
                else:
                    host.main()
            report_path, = (Path(folder) / 'f2g-profile-results').glob('*.json')
            report = json.loads(report_path.read_text(encoding='utf-8'))
        self.assertEqual(calls[1], ['wsl.exe', '--exec', 'bash', '/mnt/c/path with spaces/run.sh'])
        self.assertEqual(report['workload']['exit_code'], exit_code)
        self.assertEqual(report['workload']['final_sample'], len(report['samples'])-1)
        self.assertIn('exit_observed_host_ns', report['workload'])
        return report

    def test_launcher_starts_after_sample_and_probes_through_exit(self):
        self.run_launcher(0)

    def test_launcher_records_failed_workload_and_nonzero_exit(self):
        self.assertEqual(self.run_launcher(1)['status'], 'WORKLOAD_FAILED')

    def test_agreement_and_bounded_communication_delay(self):
        report=analyze(trace())
        self.assertEqual(report['status'],'PASS_RELATIVE')
        low,high=report['total']['clocks']['perf']['ratio_to_windows_bounds']
        self.assertLess(low,1)
        self.assertGreater(high,1)

    def test_rate_error_detected(self):
        result=analyze(trace(scale=1.0214))
        self.assertEqual(result['status'],'REVIEW')
        self.assertEqual(result['total']['clocks']['perf']['status'],'DISAGREE')
        self.assertEqual(result['total']['clocks']['raw']['status'],'PASS_RELATIVE')

    def test_jitter_prevents_false_pass(self):
        self.assertEqual(analyze(trace(round_trip=.2))['status'],'INCONCLUSIVE')

    def test_backward_utc_and_canceling_jumps_detected(self):
        samples=trace()
        for s in samples[80:160]: s['clocks']['utc']-=700_000_000
        report=analyze(samples)
        self.assertEqual(report['status'],'REVIEW')
        self.assertEqual(report['utc_backward_intervals'],1)
        self.assertEqual(report['utc_vs_raw_jumps_over_10ms'],2)
        self.assertEqual(report['total']['clocks']['utc']['status'],'PASS_RELATIVE')

    def test_canceling_rate_errors_detected_in_windows(self):
        samples=trace()
        for i,s in enumerate(samples):
            t=i*.25
            extra=.02*t if t<=30 else .02*(60-t)
            s['clocks']['perf']+=int(extra*1e9)
        report=analyze(samples)
        self.assertEqual(report['total']['clocks']['perf']['status'],'PASS_RELATIVE')
        self.assertEqual(report['status'],'REVIEW')

    def test_guest_code_compiles(self):
        compile(PEER,'wsl-peer','exec')


if __name__=='__main__':
    unittest.main(verbosity=2)
