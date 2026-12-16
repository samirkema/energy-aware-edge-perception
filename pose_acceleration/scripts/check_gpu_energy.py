"""Compare NVML energy-counter deltas with timestamped power integration.

Diagnostic only, not a replacement for the performance benchmark. Imports of
GPU packages are deferred so trace analysis can be tested without a GPU.
"""
import argparse
import csv
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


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


def measure(nv, handle, seconds, period, step=None):
    origin = time.perf_counter()
    samples = [take_sample(nv, handle, origin)]
    next_sample = time.perf_counter() + period
    end = origin + seconds
    frames = 0
    while time.perf_counter() < end:
        if step is None:
            time.sleep(min(.02, max(0, min(end, next_sample) - time.perf_counter())))
        else:
            step(frames)
            frames += 1
        if time.perf_counter() >= next_sample:
            samples.append(take_sample(nv, handle, origin))
            next_sample = time.perf_counter() + period
    samples.append(take_sample(nv, handle, origin))
    return samples, summarize(samples, frames, max_gap_s=max(1, period * 10))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--period', type=float, default=.1)
    parser.add_argument('--warmup-seconds', type=float, default=10)
    args = parser.parse_args()
    if not (math.isfinite(args.seconds) and args.seconds >= 10):
        parser.error('--seconds must be finite and at least 10')
    if not (math.isfinite(args.period) and .02 <= args.period <= 1):
        parser.error('--period must be between 0.02 and 1 seconds')
    if not (math.isfinite(args.warmup_seconds) and args.warmup_seconds >= 5):
        parser.error('--warmup-seconds must be finite and at least 5')
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ('idle.csv', 'trt_fp16.csv', 'summary.json', 'metadata.json'):
        if (args.out / name).exists():
            raise FileExistsError(f'Choose a new output folder: {args.out / name}')

    root = Path.cwd()
    weights = root / 'models/weights/yolo11n.engine'
    images = sorted((root / 'data/coco/val2017').glob('*.jpg'))[:300]
    if not weights.is_file() or len(images) < 300:
        raise FileNotFoundError('Run in ~/projects/yolo-baseline with the FP16 engine and COCO images present.')
    import pynvml as nv
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(0)
        def info(query):
            try:
                value = query(handle)
                return value.decode() if isinstance(value, bytes) else value
            except Exception as exc:
                return f'unavailable: {exc}'
        driver = nv.nvmlSystemGetDriverVersion()
        write_json(args.out / 'metadata.json', {
            'utc': datetime.now(timezone.utc).isoformat(), 'platform': platform.platform(),
            'python': sys.version, 'nvml_binding': str(nv.__file__),
            'gpu': info(nv.nvmlDeviceGetName), 'uuid': info(nv.nvmlDeviceGetUUID),
            'driver': driver.decode() if isinstance(driver, bytes) else driver,
            'enforced_power_limit_mW': info(nv.nvmlDeviceGetEnforcedPowerLimit),
            'seconds_per_phase': args.seconds, 'requested_sample_period_s': args.period,
            'warmup_seconds': args.warmup_seconds, 'weights': str(weights),
            'images': [str(p.relative_to(root)) for p in images],
            'scope': 'whole GPU; no idle subtraction; diagnostic, not performance benchmark',
            'agreement_tolerance_fraction': .20,
            'power_plausibility_ceiling_W': 500.0,
            'power_ceiling_note': 'Conservative gross-error screen for this laptop, not a sensor accuracy specification.',
        })
        summaries = {}
        def phase(name, step=None):
            print(f'{name}: recording for {args.seconds:g} seconds...', flush=True)
            phase_start = datetime.now(timezone.utc).isoformat()
            samples, result = measure(nv, handle, args.seconds, args.period, step)
            result['phase_start_utc'] = phase_start
            result['phase_end_utc'] = datetime.now(timezone.utc).isoformat()
            with (args.out / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(samples[0]))
                writer.writeheader()
                writer.writerows(samples)
            summaries[name] = result
            write_json(args.out / 'summary.json', summaries)
            print(json.dumps({name: result}, indent=2), flush=True)
        phase('idle')

        # Use the existing adapter and preserve the original evaluation code.
        sys.path[:0] = [str(root), str(root / 'evaluation')]
        import cv2
        import torch
        from scripts.square_detector import SquareDetector
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('This diagnostic expects the current single-GPU laptop configuration.')
        if '5060' not in torch.cuda.get_device_name(0) or '5060' not in str(info(nv.nvmlDeviceGetName)):
            raise RuntimeError('Verify CUDA and NVML device selection for this hardware before proceeding.')
        imgs = [cv2.imread(str(p)) for p in images]
        if any(img is None for img in imgs):
            raise ValueError('One or more COCO images could not be decoded')
        detector = SquareDetector(weights=str(weights), device='cuda:0', imgsz=640, conf=.25)
        def predict(index):
            detector.predict(imgs[index % len(imgs)])
            torch.cuda.synchronize()
        print(f'Loading engine and warming inference for at least {args.warmup_seconds:g} seconds...', flush=True)
        predict(0)  # Lazy engine initialization is outside the warmup clock.
        warmup_end = time.perf_counter() + args.warmup_seconds
        i = 0
        while time.perf_counter() < warmup_end:
            predict(i)
            i += 1
        phase('trt_fp16', predict)
        print(f'Saved diagnostic: {args.out}', flush=True)
        print('REVIEW means investigate; agreement alone does not validate absolute sensor accuracy.', flush=True)
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
