"""Read-only native Windows NVML check; standard library, no GPU workload launched."""
import argparse
import ctypes as ct
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from check_gpu_energy import measure


class NativeNVML:
    """Explicit C ABI types, including the unsigned 64-bit mJ counter."""
    def __init__(self):
        self.path = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'nvml.dll'
        self.dll = ct.CDLL(str(self.path))
        signatures = {
            'nvmlInit_v2': [], 'nvmlShutdown': [],
            'nvmlDeviceGetHandleByIndex_v2': [ct.c_uint, ct.POINTER(ct.c_void_p)],
            'nvmlDeviceGetPowerUsage': [ct.c_void_p, ct.POINTER(ct.c_uint)],
            'nvmlDeviceGetTotalEnergyConsumption': [ct.c_void_p, ct.POINTER(ct.c_ulonglong)],
            'nvmlDeviceGetEnforcedPowerLimit': [ct.c_void_p, ct.POINTER(ct.c_uint)],
            'nvmlDeviceGetName': [ct.c_void_p, ct.c_char_p, ct.c_uint],
            'nvmlDeviceGetUUID': [ct.c_void_p, ct.c_char_p, ct.c_uint],
            'nvmlSystemGetDriverVersion': [ct.c_char_p, ct.c_uint],
        }
        for name, arguments in signatures.items():
            function = getattr(self.dll, name)
            function.argtypes, function.restype = arguments, ct.c_int
        self.dll.nvmlErrorString.argtypes = [ct.c_int]
        self.dll.nvmlErrorString.restype = ct.c_char_p

    def call(self, name, *args):
        code = getattr(self.dll, name)(*args)
        if code:
            raise RuntimeError(f'{name}: NVML {code}: {self.dll.nvmlErrorString(code).decode()}')

    def scalar(self, name, handle, kind):
        value = kind()
        self.call(name, handle, ct.byref(value))
        return value.value

    def text(self, name, handle=None):
        buffer = ct.create_string_buffer(256)
        args = (buffer, len(buffer)) if handle is None else (handle, buffer, len(buffer))
        self.call(name, *args)
        return buffer.value.decode()

    def nvmlDeviceGetPowerUsage(self, handle):
        return self.scalar('nvmlDeviceGetPowerUsage', handle, ct.c_uint)

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        return self.scalar('nvmlDeviceGetTotalEnergyConsumption', handle, ct.c_ulonglong)


class FreshQueries:
    """Diagnostic hypothesis only: reacquire NVML state for every API query."""
    def __init__(self, nv, index):
        self.nv, self.index = nv, index

    def read(self, name, kind):
        self.nv.call('nvmlInit_v2')
        try:
            handle = ct.c_void_p()
            self.nv.call('nvmlDeviceGetHandleByIndex_v2', self.index, ct.byref(handle))
            return self.nv.scalar(name, handle, kind)
        finally:
            self.nv.call('nvmlShutdown')

    def nvmlDeviceGetPowerUsage(self, handle):
        return self.read('nvmlDeviceGetPowerUsage', ct.c_uint)

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        return self.read('nvmlDeviceGetTotalEnergyConsumption', ct.c_ulonglong)


def smi():
    command = ['nvidia-smi', '--query-gpu=timestamp,name,uuid,driver_version,power.draw,power.draw.average,power.draw.instant,enforced.power.limit', '--format=csv']
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return dict(command=command, exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
    except Exception as exc:
        return dict(command=command, error=repr(exc))


def analyze_cli(output):
    """nvidia-smi CSV headers contain spaces; N/A must stay unavailable."""
    rows = [{key.strip(): value.strip() if value is not None else None for key, value in row.items() if key is not None}
            for row in csv.DictReader(io.StringIO(output), skipinitialspace=True)]
    fields = {}
    for key in ('power.draw [W]', 'power.draw.average [W]', 'power.draw.instant [W]'):
        values = []
        for row in rows:
            try:
                value = float(row.get(key, ''))
            except (ValueError, TypeError):
                continue
            if math.isfinite(value):
                values.append(value)
        fields[key] = dict(valid_numeric=len(values), missing=len(rows)-len(values),
                           minimum=min(values) if values else None, maximum=max(values) if values else None,
                           nonpositive=sum(v <= 0 for v in values), over_500W=sum(v > 500 for v in values))
    bad = not rows or any(v['missing'] or v['nonpositive'] or v['over_500W'] for v in fields.values())
    return dict(samples=len(rows), uuids=sorted({r.get('uuid', '') for r in rows}), fields=fields,
                status='REVIEW' if bad else 'NO_GROSS_SPIKES_OBSERVED_NOT_CALIBRATED')


def cli_probe(seconds, gpu_index, output):
    command = ['nvidia-smi', '--id', str(gpu_index),
               '--query-gpu=timestamp,uuid,power.draw,power.draw.average,power.draw.instant,pstate,clocks.current.sm',
               '--format=csv,nounits', '--loop-ms=250']
    report = dict(command=command, started_utc=datetime.now(timezone.utc).isoformat(),
                  scope='Bounded native NVIDIA CLI probe; no workload launched, background activity uncontrolled. '
                        'Same GPU sensor as NVML, not independent calibration.')
    print(f'Recording native NVIDIA CLI power for {seconds:g} seconds...', flush=True)
    start = time.perf_counter()
    try:
        process = subprocess.run(command, capture_output=True, timeout=seconds)
        data, errors = process.stdout, process.stderr
        report['exit_code'] = process.returncode
    except subprocess.TimeoutExpired as exc:
        data, errors = exc.stdout or b'', exc.stderr or b''
        report['termination'] = 'Expected sampling timeout; subprocess.run stopped its own nvidia-smi process'
    report['elapsed_host_s'] = time.perf_counter() - start
    (output / 'samples.csv').write_bytes(data)
    report['stderr'] = errors.decode(errors='replace')
    report.update(analyze_cli(data.decode(errors='replace')))
    if report.get('exit_code', 0):
        report['status'] = 'REVIEW'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--cli-only', action='store_true', help='Use NVIDIA nvidia-smi directly instead of ctypes NVML')
    parser.add_argument('--fresh-handles', action='store_true', help='Diagnostic: initialize/shutdown NVML around each query')
    args = parser.parse_args()
    if platform.system() != 'Windows':
        parser.error('Run with Windows Python, outside Ubuntu')
    if not math.isfinite(args.seconds) or not 10 <= args.seconds <= 300 or args.gpu_index < 0:
        parser.error('Use 10-300 seconds and a nonnegative GPU index')
    if args.cli_only and args.fresh_handles:
        parser.error('--fresh-handles applies to the direct NVML probe, not nvidia-smi')
    output = Path(__file__).resolve().parents[1] / 'f2g-profile-results' / (
        ('windows-energy-cli-' if args.cli_only else 'windows-energy-check-') + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ'))
    output.mkdir(parents=True, exist_ok=False)
    if args.cli_only:
        report = cli_probe(args.seconds, args.gpu_index, output)
        report['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print(json.dumps(report, indent=2), flush=True)
        print('Saved diagnostic:', output, flush=True)
        return
    report = dict(status='INCOMPLETE', seconds=args.seconds, gpu_index=args.gpu_index, fresh_handles=args.fresh_handles,
                  platform=platform.platform(), python=sys.version,
                  scope='Native Windows sensor diagnostic, no workload launched. Background activity is uncontrolled. '
                        'Different OS/API binding, same GPU/driver/sensors: not independent calibration.',
                  source='https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html',
                  binding='ctypes explicit c_uint power (mW), c_ulonglong energy (mJ)',
                  script_hashes={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ('check_f2g_energy_host.py', 'check_gpu_energy.py')})
    nv, initialized = None, False
    try:
        report['nvidia_smi_before'] = smi()
        nv = NativeNVML()
        nv.call('nvmlInit_v2')
        initialized = True
        handle = ct.c_void_p()
        nv.call('nvmlDeviceGetHandleByIndex_v2', args.gpu_index, ct.byref(handle))
        report.update(library=str(nv.path), library_sha256=hashlib.sha256(nv.path.read_bytes()).hexdigest(),
                      gpu=nv.text('nvmlDeviceGetName', handle), uuid=nv.text('nvmlDeviceGetUUID', handle),
                      driver=nv.text('nvmlSystemGetDriverVersion'))
        try:
            report['power_limit_W'] = nv.scalar('nvmlDeviceGetEnforcedPowerLimit', handle, ct.c_uint) / 1000
        except RuntimeError as exc:
            report['power_limit_error'] = str(exc)
        sampler = nv
        if args.fresh_handles:
            nv.call('nvmlShutdown')
            initialized = False
            sampler = FreshQueries(nv, args.gpu_index)
        print(f'Native Windows NVML: recording {args.seconds:g} seconds; fresh_handles={args.fresh_handles}; no GPU workload launched.', flush=True)
        report['started_utc'] = datetime.now(timezone.utc).isoformat()
        samples, summary = measure(sampler, handle, args.seconds, .25)
        report['ended_utc'] = datetime.now(timezone.utc).isoformat()
        with (output / 'samples.csv').open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
            writer.writeheader()
            writer.writerows(samples)
        report.update(status=summary['status'], analysis=summary)
        report['nvidia_smi_after'] = smi()
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as exc:
        report['error'] = repr(exc)
        raise
    finally:
        if initialized:
            try:
                nv.call('nvmlShutdown')
            except Exception as exc:
                report['shutdown_error'] = repr(exc)
        (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print('Saved diagnostic:', output, flush=True)


if __name__ == '__main__':
    main()
