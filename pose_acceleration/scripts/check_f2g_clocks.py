"""Read-only host-clock diagnostic; no GPU or third-party packages required."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=240)
    parser.add_argument('--interval', type=float, default=0.25)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.samples < 1 or not 0 < args.interval <= 60:
        parser.error('samples must be positive; interval must be in (0, 60] seconds')
    output = args.output or (Path(__file__).resolve().parents[1] / 'f2g-profile-results' /
                            ('clock-check-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ') + '.json'))
    output.parent.mkdir(parents=True, exist_ok=True)
    readers = {'perf': time.perf_counter_ns, 'utc': time.time_ns,
               'monotonic': time.monotonic_ns}
    for name in ('CLOCK_MONOTONIC_RAW', 'CLOCK_BOOTTIME'):
        if hasattr(time, name):
            clock_id = getattr(time, name)
            readers[name] = lambda cid=clock_id: time.clock_gettime_ns(cid)

    def snapshot():
        start = time.perf_counter_ns()
        values = {name: read() for name, read in readers.items()}
        values['snapshot_span_ns'] = time.perf_counter_ns() - start
        return values

    metadata = {'platform': platform.platform(), 'clock_info': {
        name: vars(time.get_clock_info(name)) for name in ('perf_counter', 'monotonic', 'time')}}
    for name in ('current_clocksource', 'available_clocksource'):
        path = Path('/sys/devices/system/clocksource/clocksource0') / name
        try:
            metadata[name] = path.read_text().strip()
        except OSError as exc:
            metadata[name] = str(exc)
    try:
        proc = subprocess.run(['timedatectl', 'status'], capture_output=True, text=True, timeout=5)
        metadata['timedatectl'] = {'returncode': proc.returncode, 'stdout': proc.stdout, 'stderr': proc.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        metadata['timedatectl'] = str(exc)
    print(f'Recording {args.samples} intervals (~{args.samples * args.interval:g} seconds); keep laptop awake.', flush=True)
    samples = [snapshot()]
    for _ in range(args.samples):
        time.sleep(args.interval)
        samples.append(snapshot())
    differences = []
    for previous, current in zip(samples, samples[1:]):
        elapsed = {name: (current[name] - previous[name]) / 1e9 for name in readers}
        differences.append({name: value - elapsed['perf'] for name, value in elapsed.items() if name != 'perf'})
    totals = {name: (samples[-1][name] - samples[0][name]) / 1e9 for name in readers}
    report = {'metadata': metadata, 'interval_s': args.interval, 'samples': samples,
              'elapsed_s': totals,
              'max_interval_difference_from_perf_s': {
                  name: max(abs(row[name]) for row in differences) for name in differences[0]},
              'interval_differences_from_perf_s': differences,
              'interpretation': 'Idle diagnostic only. Clock agreement is not independent calibration or validation under GPU load. No clock settings were changed.'}
    with output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    print(json.dumps({key: report[key] for key in ('elapsed_s', 'max_interval_difference_from_perf_s')}, indent=2))
    print('Saved diagnostic:', output)


if __name__ == '__main__':
    main()
