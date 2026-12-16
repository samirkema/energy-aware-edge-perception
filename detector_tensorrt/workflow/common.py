import csv
import hashlib
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAGS = ('pytorch_fp32', 'pytorch_fp16', 'trt_fp16', 'trt_int8')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str), encoding='utf-8')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clocks():
    result = {'perf': time.perf_counter(), 'utc': time.time()}
    if hasattr(time, 'CLOCK_MONOTONIC_RAW'):
        result['raw'] = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    return result


def compare_clocks(start, end, tolerance=.01):
    spans = {k: end[k] - start[k] for k in start}
    good = all(math.isfinite(v) and v > 0 for v in spans.values())
    ratios = {k + '_to_perf': v / spans['perf'] for k, v in spans.items()} if good else {}
    good = good and all(abs(r-1) <= tolerance for r in ratios.values())
    return {'spans_s': spans, 'ratios': ratios, 'consistent': good,
            'tolerance_fraction': tolerance}


def check_clock(seconds=10):
    start = clocks()
    time.sleep(seconds)
    return compare_clocks(start, clocks())
