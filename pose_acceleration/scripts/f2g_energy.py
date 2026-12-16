"""NVML sampling and conservative energy diagnostics; no torch dependency."""
import csv
import math
import threading
import time


def raw_time():
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def clocks():
    return dict(raw=raw_time(), perf=time.perf_counter(), utc=time.time())


def integrate(rows, prefix, key, start, end):
    """Clip a bracketed trace to the exact inference interval, without extrapolation."""
    points = [(r[prefix + '_raw_s'], r[key]) for r in rows]
    if len(points) < 2 or any(v is None or not math.isfinite(v) or not math.isfinite(t) for t, v in points):
        raise ValueError(prefix + ': missing/nonfinite samples')
    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        raise ValueError(prefix + ': non-increasing timestamps')
    if not points[0][0] <= start < end <= points[-1][0]:
        raise ValueError(prefix + ': trace does not bracket workload')
    clipped = []
    for a, b in zip(points, points[1:]):
        lo, hi = max(start, a[0]), min(end, b[0])
        if hi <= lo:
            continue
        value = lambda t: a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0])
        if not clipped:
            clipped.append((lo, value(lo)))
        clipped.append((hi, value(hi)))
    integral = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(clipped, clipped[1:]))
    return integral, clipped[-1][1] - clipped[0][1]


def summarize(rows, start, end, objects, ceiling_w=500.0):
    issues = []
    duration = end['raw'] - start['raw']
    if duration <= 0 or objects <= 0:
        raise ValueError('Nonpositive workload duration or object count')
    result = dict(objects=objects, start=start, end=end, duration_raw_s=duration,
                  samples=len(rows), power_integral_J=None, counter_J=None,
                  diagnostic_J_per_object=None, accepted_J_per_object=None,
                  average_W=None, counter_to_power_ratio=None,
                  workload_ms_per_object=duration * 1000 / objects,
                  power_ceiling_W=ceiling_w)
    if duration < 30:
        issues.append('measurement shorter than 30 seconds')
    if len(rows) < 30:
        issues.append('fewer than 30 telemetry samples')
    for clock in ('perf', 'utc'):
        ratio = (end[clock] - start[clock]) / duration
        result[clock + '_to_raw_ratio'] = ratio
        if abs(ratio - 1) > .001:
            issues.append(clock + ' differs from raw duration by more than 0.1%')
    for prefix, key in (('power', 'power_W'), ('counter', 'counter_mJ')):
        try:
            area, delta = integrate(rows, prefix, key, start['raw'], end['raw'])
        except ValueError as exc:
            issues.append(str(exc))
            continue
        gaps = [b[prefix + '_raw_s'] - a[prefix + '_raw_s'] for a, b in zip(rows, rows[1:])]
        result[prefix + '_max_gap_s'] = max(gaps)
        if max(gaps) > 1:
            issues.append(prefix + ': sampling gap exceeds 1 second')
        if any(r[prefix + '_query_ms'] > 100 for r in rows):
            issues.append(prefix + ': query exceeds 100 ms')
        values = [r[key] for r in rows]
        if prefix == 'power':
            result.update(power_integral_J=area, average_W=area / duration,
                          diagnostic_J_per_object=area / objects, peak_W=max(values))
            if any(v <= 0 or v > ceiling_w for v in values):
                issues.append('power: nonpositive or above plausibility ceiling')
        else:
            result['counter_J'] = delta / 1000
            if any(b < a for a, b in zip(values, values[1:])) or delta <= 0:
                issues.append('counter: reset/decrease or no increase')
            if delta / 1000 / duration > ceiling_w:
                issues.append('counter: implied power above plausibility ceiling')
    if result['power_integral_J'] and result['counter_J'] is not None:
        ratio = result['counter_J'] / result['power_integral_J']
        result['counter_to_power_ratio'] = ratio
        if abs(ratio - 1) > .20:
            issues.append('counter and power integral differ by more than 20%')
    if any(b['utc_s'] < a['utc_s'] for a, b in zip(rows, rows[1:])):
        issues.append('UTC moved backwards during sampling')
    for clock in ('utc', 'perf'):
        if any(abs((b[clock + '_s'] - a[clock + '_s']) - (b['raw_s'] - a['raw_s'])) > .01
               for a, b in zip(rows, rows[1:])):
            issues.append(clock + ': interval differs from raw by more than 10 ms')
    result['issues'] = issues
    result['status'] = 'REVIEW' if issues else 'INTERNAL_AGREEMENT_ONLY'
    if not issues:
        result['accepted_J_per_object'] = result['diagnostic_J_per_object']
    result['scope'] = 'Whole-GPU telemetry estimate, no idle subtraction; internal agreement is not absolute sensor calibration.'
    return result


class Recorder:
    def __init__(self, nv, handle, path, period=.1):
        self.nv, self.handle, self.path, self.period = nv, handle, path, period
        self.rows = []
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.error = None

    def sample(self):
        stamp = clocks()
        row = {key + '_s': value for key, value in stamp.items()}
        for prefix, key, method, divisor in (
                ('power', 'power_W', 'nvmlDeviceGetPowerUsage', 1000),
                ('counter', 'counter_mJ', 'nvmlDeviceGetTotalEnergyConsumption', 1)):
            before = raw_time()
            try:
                value = getattr(self.nv, method)(self.handle)
                row[key] = value / divisor
                row[prefix + '_error'] = ''
            except Exception as exc:
                row[key] = None
                row[prefix + '_error'] = repr(exc)
            after = raw_time()
            row[prefix + '_raw_s'] = (before + after) / 2
            row[prefix + '_query_ms'] = (after - before) * 1000
        return row

    def run(self):
        try:
            with self.path.open('x', newline='', encoding='utf-8') as stream:
                writer = None
                while True:
                    row = self.sample()
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    self.rows.append(row)
                    self.ready.set()
                    if self.stop_event.wait(self.period):
                        # This last sample brackets the workload's end.
                        row = self.sample()
                        writer.writerow(row)
                        stream.flush()
                        self.rows.append(row)
                        break
        except BaseException as exc:
            self.error = exc
            self.ready.set()

    def __enter__(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        if not self.ready.wait(10):
            self.stop_event.set()
            raise RuntimeError('NVML sampler did not start within 10 seconds')
        if self.error:
            raise self.error
        return self

    def __exit__(self, kind, value, traceback):
        self.stop_event.set()
        self.thread.join(10)
        if kind is None:
            if self.thread.is_alive():
                raise RuntimeError('NVML sampler did not stop; partial trace retained')
            if self.error:
                raise self.error
