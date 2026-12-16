"""Compare NVML energy-counter deltas with timestamped power integration.

Diagnostic only, not a replacement for the performance benchmark. Imports of
GPU packages are deferred so trace analysis can be tested without a GPU.
"""
import math
import time


def summarize(samples, frames=0, max_gap_s=1.0, power_ceiling_w=500.0):
    """Keep invalid/missing telemetry missing; report internal agreement only."""
    issues = []
    result = {'samples': len(samples), 'frames': frames, 'power_integral_J': None,
              'counter_J': None, 'counter_to_power_ratio': None,
              'counter_decreases': None, 'counter_implied_average_W': None,
              'power_integral_raw_J': None, 'power_ceiling_W': power_ceiling_w}
    for prefix, key in [('power', 'power_W'), ('counter', 'counter_mJ')]:
        valid = len(samples) >= 2 and all(
            s[key] is not None and math.isfinite(s[key]) for s in samples)
        if not valid:
            issues.append(f'{prefix}: missing or nonfinite samples')
            continue
        timestamps = [s[prefix + '_time_s'] for s in samples]
        gaps = [b-a for a, b in zip(timestamps, timestamps[1:])]
        if any(g <= 0 for g in gaps):
            issues.append(f'{prefix}: timestamps not strictly increasing')
            continue
        duration = timestamps[-1] - timestamps[0]
        if any(s.get(prefix + '_query_ms', 0) > 100 for s in samples):
            issues.append(f'{prefix}: query took more than 100 ms; inspect timestamp uncertainty')
        result[prefix + '_window_s'] = duration
        result[prefix + '_max_gap_s'] = max(gaps)
        if max(gaps) > max_gap_s:
            issues.append(f'{prefix}: sampling gap exceeds {max_gap_s:g} s')
        values = [s[key] for s in samples]
        if prefix == 'power':
            if any(v <= 0 for v in values):
                issues.append('power: nonpositive reading')
                continue
            energy = sum(dt * (a+b) / 2 for dt, a, b in zip(gaps, values, values[1:]))
            result['power_integral_raw_J'] = energy
            result['power_peak_W'] = max(values)
            result['power_spike_samples'] = sum(v > power_ceiling_w for v in values)
            if result['power_spike_samples']:
                issues.append(f'power: implausible reading above {power_ceiling_w:g} W; whole phase rejected, no clipping')
                continue
            result['power_integral_J'] = energy
            result['power_time_weighted_average_W'] = energy / duration
        else:
            decreases = sum(b < a for a, b in zip(values, values[1:]))
            result['counter_decreases'] = decreases
            result['counter_unchanged_intervals'] = sum(b == a for a, b in zip(values, values[1:]))
            result['counter_endpoint_delta_mJ'] = values[-1] - values[0]
            if decreases or values[-1] <= values[0]:
                issues.append('counter: reset/decrease or no net increase')
                continue
            result['counter_J'] = (values[-1] - values[0]) / 1000
            result['counter_implied_average_W'] = result['counter_J'] / duration
            if result['counter_implied_average_W'] > power_ceiling_w:
                issues.append(f'counter: implied average exceeds {power_ceiling_w:g} W')
    if result['counter_J'] is not None and result['power_integral_J'] is not None:
        ratio = result['counter_J'] / result['power_integral_J']
        result['counter_to_power_ratio'] = ratio
        if abs(ratio - 1) > .20:
            issues.append('counter and power integral differ by more than 20%')
    result['issues'] = issues
    result['status'] = 'REVIEW' if issues else 'INTERNAL_AGREEMENT_ONLY'
    # This tolerance is a diagnostic heuristic, not a sensor accuracy guarantee.
    return result


def take_sample(nv, handle, origin):
    row = {'sample_start_unix_s': time.time()}
    for prefix, key, query, divisor in [
        ('power', 'power_W', nv.nvmlDeviceGetPowerUsage, 1000),
        ('counter', 'counter_mJ', nv.nvmlDeviceGetTotalEnergyConsumption, 1),
    ]:
        start = time.perf_counter()
        try:
            raw = query(handle)
            row[key] = raw if divisor == 1 else raw / divisor
            row[prefix + '_error'] = ''
        except Exception as exc:
            row[key] = None
            row[prefix + '_error'] = f'{type(exc).__name__}: {exc}'
        end = time.perf_counter()
        row[prefix + '_time_s'] = (start + end) / 2 - origin
        row[prefix + '_query_ms'] = 1000 * (end - start)
    return row
