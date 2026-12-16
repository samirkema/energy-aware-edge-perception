"""Add diagnostic CPU call profiling and a trace to the validated four-way run.

The measured implementation and adapter hashes stay unchanged. Extra profiling
runs after components-both, outside every ordinary and component timing pass.
"""
import cProfile
import io
from pathlib import Path
import pstats
import sys

import benchmark_f2g_radio_moe as benchmark
import profile_f2g_original as original
from f2g_radio_trt import replace_method


def check_prediction(reference, candidate):
    import numpy as np
    for key in ('rotation', 'translation_m', 'size_m', 'points_cam_m'):
        if key not in reference or key not in candidate:
            raise AssertionError('Missing prediction field: ' + key)
        a, b = np.asarray(reference[key]), np.asarray(candidate[key])
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError('Invalid prediction field: ' + key)
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-5,
                                   err_msg='Detailed profiling changed ' + key)


def collect_details(predict, torch, output, ranges, cpu_iterations=10, trace_iterations=3):
    """Profile the active combined variant; caller owns optimization contexts."""
    output = Path(output)
    report = {'status': 'RUNNING', 'variant': 'both', 'cpu_iterations': cpu_iterations,
              'trace_iterations': trace_iterations,
              'script_sha256': original.digest(Path(__file__)),
              'scope': 'Diagnostic only; extra profiler calls excluded from benchmark timing. '
                       'CPU cumulative times include nested work/waits; do not sum them. '
                       'CUDA events measure stream time, not pure kernel time. '
                       'Missing CUDA activities do not establish an absence of GPU work.'}
    original.write_json(output / 'bottleneck_status.json', report)

    def one():
        ranges.begin()
        result = predict()
        torch.cuda.synchronize()
        return result

    reference = one()
    # Profile preprocess only, including native calls below it. Keep other model
    # work outside cProfile so GPU synchronization cannot dominate this report.
    estimator = ranges._bottleneck_estimator
    preprocess = estimator.preprocess
    cpu = cProfile.Profile()

    def profiled_preprocess(*args, **kwargs):
        return cpu.runcall(preprocess, *args, **kwargs)

    print(f'Detailed combined profile: {cpu_iterations} preprocessing calls, then a short operator trace...', flush=True)
    with replace_method(estimator, 'preprocess', profiled_preprocess):
        for _ in range(cpu_iterations):
            check_prediction(reference, one())
    cpu.dump_stats(str(output / 'preprocess.prof'))
    for sort, name in (('cumulative', 'preprocess-cumulative.txt'), ('tottime', 'preprocess-self.txt')):
        stream = io.StringIO()
        pstats.Stats(cpu, stream=stream).sort_stats(sort).print_stats(60)
        (output / name).write_text(stream.getvalue(), encoding='utf-8')
    rows = []
    for (file, line, function), (primitive, calls, self_s, cumulative_s, _) in pstats.Stats(cpu).stats.items():
        rows.append(dict(file=file, line=line, function=function, calls=calls,
                         primitive_calls=primitive, self_ms=self_s * 1000,
                         cumulative_ms=cumulative_s * 1000))
    original.write_json(output / 'preprocess_calls.json', sorted(rows, key=lambda x: -x['cumulative_ms']))
    report['preprocess_profile'] = 'COMPLETE; totals over all profiled calls, not warmed latency'

    previous_trace = ranges.trace
    trace = {'status': 'UNAVAILABLE', 'attempts': []}
    try:
        ranges.trace = True
        for cuda in (True, False):
            label = 'cpu-cuda' if cuda else 'cpu-only'
            activities = [torch.profiler.ProfilerActivity.CPU]
            if cuda:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            try:
                with torch.profiler.profile(activities=activities, record_shapes=True,
                                            profile_memory=False, with_stack=False) as prof:
                    for _ in range(trace_iterations):
                        candidate = one()
                        prof.step()
                check_prediction(reference, candidate)
                prof.export_chrome_trace(str(output / ('trace-' + label + '.json')))
                (output / ('operators-' + label + '.txt')).write_text(
                    prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=60), encoding='utf-8')
                events = list(prof.events())
                cuda_events = sum(str(event.device_type).endswith('CUDA') for event in events)
                trace.update(status='CUDA_ACTIVITIES_PRESENT' if cuda_events else 'CPU_ONLY; CUDA activities unavailable',
                             cuda_events=cuda_events, file='trace-' + label + '.json')
                break
            except AssertionError:
                raise  # Never hide prediction disagreement as a profiler problem.
            except Exception as exc:
                trace['attempts'].append({'mode': label, 'error': repr(exc)})
    finally:
        ranges.trace = previous_trace
    check_prediction(reference, one())
    report.update(status='COMPLETE', prediction_check='PASS', trace=trace)
    original.write_json(output / 'bottleneck_status.json', report)
    print('Detailed profile saved. Trace status: ' + trace['status'], flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parsed = original.arguments(argv)
    if not parsed.radio_moe_ab or parsed.radio_trt_mode != 'fp32':
        raise SystemExit('Detailed profile currently requires --radio-moe-ab --radio-trt-mode fp32')
    base_pass, base_install = benchmark.run_pass, benchmark.install_ranges
    called = []

    def install(ranges, estimator):
        base_install(ranges, estimator)
        ranges._bottleneck_estimator = estimator

    def detailed_pass(predict, torch, count, output, name, ranges=None):
        result = base_pass(predict, torch, count, output, name, ranges)
        if name == 'components-both':
            if ranges is None or called:
                raise RuntimeError('Expected exactly one instrumented combined pass')
            collect_details(predict, torch, output, ranges)
            called.append(name)
        return result

    with replace_method(benchmark, 'install_ranges', install), replace_method(benchmark, 'run_pass', detailed_pass):
        original.main(argv)
    if not called:
        raise RuntimeError('Combined profiling pass did not run')


if __name__ == '__main__':
    main()
