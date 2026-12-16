"""Read-only Windows-to-WSL elapsed-clock comparison; Python standard library only."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import queue
import subprocess
import threading
import time


PEER = r'''
import json, platform, subprocess, sys, time
from pathlib import Path
def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=3)
        return dict(returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
    except Exception as e:
        return dict(error=str(e))
meta = dict(platform=platform.platform(),
    clock_info={k:vars(time.get_clock_info(k)) for k in ('perf_counter','monotonic','time')},
    services=command(['systemctl','show','systemd-timesyncd.service','chrony.service','ntp.service',
                      '--property=Id,LoadState,ActiveState,UnitFileState']),
    timedatectl=command(['timedatectl','status']))
for name, path in [('clocksource','/sys/devices/system/clocksource/clocksource0/current_clocksource'),
                   ('kernel_command_line','/proc/cmdline')]:
    try: meta[name] = Path(path).read_text().strip()
    except OSError as e: meta[name] = str(e)
print(json.dumps(dict(ready=True, metadata=meta)),flush=True)
for line in sys.stdin:
    request=json.loads(line)
    if request.get('quit'): break
    stamp=dict(perf=time.perf_counter_ns(), utc=time.time_ns(),
               raw=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW))
    print(json.dumps(dict(id=request['id'], clocks=stamp)),flush=True)
'''


def window(first, last, tolerance):
    # Each guest read occurred between the host request and response timestamps.
    lower = (last['host_before_ns'] - first['host_after_ns']) / 1e9
    upper = (last['host_after_ns'] - first['host_before_ns']) / 1e9
    if lower <= 0:
        raise ValueError('Overlapping host bounds')
    result = dict(host_elapsed_bounds_s=[lower, upper], clocks={})
    for key in ('perf', 'raw', 'utc'):
        elapsed = (last['clocks'][key] - first['clocks'][key]) / 1e9
        low, high = elapsed / upper, elapsed / lower
        if low >= 1-tolerance and high <= 1+tolerance:
            status = 'PASS_RELATIVE'
        elif high < 1-tolerance or low > 1+tolerance:
            status = 'DISAGREE'
        else:
            status = 'INCONCLUSIVE'
        result['clocks'][key] = dict(guest_elapsed_s=elapsed, ratio_to_windows_bounds=[low, high], status=status)
    return result


def analyze(samples, tolerance=0.001):
    if len(samples) < 2:
        raise ValueError('At least two samples are required')
    total = window(samples[0], samples[-1], tolerance)
    windows, anchor = [], 0
    for index in range(1, len(samples)):
        if samples[index]['host_before_ns'] - samples[anchor]['host_after_ns'] >= 10e9:
            windows.append(window(samples[anchor], samples[index], tolerance))
            anchor = index
    backwards = sum(b['clocks']['utc'] < a['clocks']['utc'] for a,b in zip(samples,samples[1:]))
    corrections = [(b['clocks']['utc']-a['clocks']['utc'] -
                    b['clocks']['raw']+a['clocks']['raw'])/1e9 for a,b in zip(samples,samples[1:])]
    jumps = sum(abs(value) > 0.01 for value in corrections)
    statuses = [c['status'] for w in [total]+windows for c in w['clocks'].values()]
    status = ('REVIEW' if 'DISAGREE' in statuses or backwards or jumps else
              'INCONCLUSIVE' if 'INCONCLUSIVE' in statuses or not windows else 'PASS_RELATIVE')
    return dict(status=status, tolerance_fraction=tolerance, total=total, windows=windows,
                utc_backward_intervals=backwards, utc_vs_raw_jumps_over_10ms=jumps,
                max_round_trip_ms=max(s['host_after_ns']-s['host_before_ns'] for s in samples)/1e6,
                scope='Relative agreement with Windows QPC, not external calibration or GPU-load validation. No clock settings changed.')


def reader(stream, sink):
    for line in stream:
        sink.put(line)
    sink.put(None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distro', help='WSL distribution; omitted uses the default')
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--label', default='before', choices=('before','after','repeat'))
    parser.add_argument('--run-script', help='Absolute Ubuntu .sh path; launch after first clock sample and probe until it exits')
    args = parser.parse_args()
    if platform.system() != 'Windows':
        parser.error('Run this script in Windows PowerShell, not inside Ubuntu')
    if not 30 <= args.seconds <= 600:
        parser.error('--seconds must be between 30 and 600')
    if args.run_script and (not args.run_script.startswith('/') or not args.run_script.endswith('.sh')):
        parser.error('--run-script requires an absolute Ubuntu .sh path')
    output = Path(__file__).resolve().parents[1] / 'f2g-profile-results' / (
        'host-clock-' + args.label + '-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ') + '.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    wsl = ['wsl.exe'] + (['--distribution',args.distro] if args.distro else [])
    command = wsl + ['--exec','python3','-u','-c',PEER]
    report = dict(status='INCOMPLETE', host=platform.platform(),
                  host_clock=vars(time.get_clock_info('perf_counter')), distro=args.distro or 'default',
                  label=args.label, samples=[])
    process = None
    workload = None
    stderr = queue.Queue()
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', bufsize=1)
        stdout = queue.Queue()
        threading.Thread(target=reader,args=(process.stdout,stdout),daemon=True).start()
        threading.Thread(target=reader,args=(process.stderr,stderr),daemon=True).start()
        def receive(timeout):
            line = stdout.get(timeout=timeout)
            if line is None:
                raise RuntimeError('WSL peer exited; inspect saved stderr')
            return json.loads(line)
        ready = receive(30)
        if ready.get('ready') is not True:
            raise RuntimeError('Missing peer-ready handshake')
        report['guest'] = ready['metadata']
        duration_label = 'until the Ubuntu runner exits' if args.run_script else f'for {args.seconds:g} Windows seconds'
        print(f'WSL ready. Comparing clocks {duration_label}; keep laptop awake.',flush=True)
        started = time.perf_counter()
        index = 0
        while True:
            before = time.perf_counter_ns()
            process.stdin.write(json.dumps(dict(id=index))+'\n')
            process.stdin.flush()
            response = receive(10)
            after = time.perf_counter_ns()
            if response.get('id') != index:
                raise RuntimeError('Peer response ID mismatch')
            report['samples'].append(dict(host_before_ns=before,host_after_ns=after,clocks=response['clocks']))
            if args.run_script:
                if workload is None:
                    report['workload'] = dict(script=args.run_script, launched_after_sample=index,
                                              host_launch_ns=time.perf_counter_ns())
                    # Argument list preserves spaces; no shell interpolation or background window.
                    workload = subprocess.Popen(wsl + ['--exec', 'bash', args.run_script])
                    print('Ubuntu benchmark launched; clock sampling continues in this window.', flush=True)
                elif workload.poll() is not None:
                    # Take one more sample AFTER exit observation to bracket all workload activity.
                    if 'exit_observed_host_ns' in report['workload']:
                        report['workload']['final_sample'] = index
                        break
                    report['workload'].update(exit_code=workload.returncode,
                                               exit_observed_host_ns=time.perf_counter_ns())
            elif time.perf_counter()-started >= args.seconds:
                break
            time.sleep(0.25)
            index += 1
        report['analysis'] = analyze(report['samples'])
        report['status'] = report['analysis']['status']
        if workload is not None and workload.returncode != 0:
            report['status'] = 'WORKLOAD_FAILED'
        print(json.dumps(report['analysis']['total'],indent=2))
        print('Status:',report['status'])
        print('Relative clock check only; inspect the workload result and sensor checks separately.')
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        if workload is not None and workload.poll() is None:
            report['workload']['incomplete'] = True
            print('Clock probe interrupted. Ubuntu workload may still be running; check it before starting another run.', flush=True)
        if process is not None:
            if process.poll() is None:
                try:
                    process.stdin.write('{"quit":true}\n'); process.stdin.flush()
                    process.wait(timeout=2)
                except (OSError,subprocess.TimeoutExpired):
                    process.kill(); process.wait(timeout=5)
            report['peer_exit_code'] = process.returncode
        errors = []
        while not stderr.empty():
            line = stderr.get_nowait()
            if line is not None: errors.append(line)
        report['stderr'] = ''.join(errors)
        with output.open('x',encoding='utf-8') as f:
            json.dump(report,f,indent=2); f.write('\n')
        print('Saved diagnostic:',output,flush=True)
    if workload is not None and workload.returncode != 0:
        raise SystemExit(workload.returncode or 1)


if __name__ == '__main__':
    main()
