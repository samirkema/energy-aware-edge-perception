"""Tests of bench/energy.py with a fake pynvml (no GPU needed).

Run from the repository root:  python -m pytest evaluation/tests/test_energy.py -q
"""

import math
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import energy  # noqa: E402


def fake_nvml(power_w=40.0, counter_factor=1.0, limit_w=90.0, spike_at=None, instant=False):
    """A pynvml stand-in: constant power, a counter that runs `counter_factor` times too fast."""
    t0 = time.perf_counter()
    nv = types.SimpleNamespace(NVML_TEMPERATURE_GPU=0)
    nv.nvmlInit = lambda: None
    nv.nvmlDeviceGetHandleByIndex = lambda i: "h"
    nv.nvmlDeviceGetName = lambda h: "FakeGPU"
    nv.nvmlDeviceGetTemperature = lambda h, k: 50
    nv.nvmlDeviceGetEnforcedPowerLimit = lambda h: limit_w * 1e3
    nv.nvmlDeviceGetTotalEnergyConsumption = lambda h: (time.perf_counter() - t0) * power_w * counter_factor * 1e3

    def usage(h):
        if spike_at is not None and time.perf_counter() - t0 > spike_at:
            return 5_000_000  # 5 kW
        return power_w * 1e3

    nv.nvmlDeviceGetPowerUsage = usage

    def fields(h, ids):
        if not instant:
            return [types.SimpleNamespace(nvmlReturn=1, value=None)]
        return [types.SimpleNamespace(nvmlReturn=0, value=types.SimpleNamespace(uiVal=int(usage(h))))]

    nv.nvmlDeviceGetFieldValues = fields
    return nv


def measure(monkeypatch, tmp_path, seconds=0.5, **kw):
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml(**kw))
    meter = energy.NvmlMeter(period=0.01)
    assert meter.available
    meter.start()
    time.sleep(seconds)
    out = meter.stop()
    meter.save_trace(tmp_path / "power.csv")
    return meter, out


def test_integral_matches_constant_power(monkeypatch, tmp_path):
    meter, out = measure(monkeypatch, tmp_path)
    window = 0.5  # the sleep; start/stop overhead stays well under 10 %
    assert out["gpu_energy_source"] == "nvml_power_integral"
    assert out["gpu_energy_check"] == "ok"
    assert out["gpu_power_avg_W"] == pytest.approx(40.0, rel=1e-6)
    assert out["gpu_energy_J"] == pytest.approx(40.0 * window, rel=0.1)
    lines = (tmp_path / "power.csv").read_text().splitlines()
    assert lines[0] == "t_s,power_W,query_ms" and len(lines) - 1 == out["gpu_power_samples"]


def test_broken_counter_is_flagged_not_used(monkeypatch, tmp_path):
    _, out = measure(monkeypatch, tmp_path, counter_factor=50.0)  # like the WSL2 laptop
    assert out["gpu_energy_check"] == "counter_disagrees"
    assert out["gpu_power_avg_W"] == pytest.approx(40.0, rel=1e-6)
    assert out["gpu_energy_counter_ratio"] == pytest.approx(50.0, rel=0.1)


def test_spike_invalidates_energy(monkeypatch, tmp_path):
    _, out = measure(monkeypatch, tmp_path, spike_at=0.25)
    assert out["gpu_energy_check"].startswith("trace_invalid:spike")
    assert math.isnan(out["gpu_energy_J"]) and math.isnan(out["gpu_power_avg_W"])


def test_instant_power_preferred(monkeypatch, tmp_path):
    meter, out = measure(monkeypatch, tmp_path, instant=True)
    assert meter.power_source == "instant" and out["gpu_power_source"] == "instant"
    assert out["gpu_power_avg_W"] == pytest.approx(40.0, rel=1e-6)


def test_integrate_and_checks():
    trace = [(1.0, 10.0), (2.0, 30.0)]
    # [0, 1] held at 10 W, [1, 2] trapezoid 20 W, [2, 3] held at 30 W
    assert energy.integrate(trace, 0.0, 3.0) == pytest.approx(10 + 20 + 30)
    times = [i * 0.1 for i in range(20)]
    assert energy.check_trace(times, [40.0] * 20, [0.001] * 20, 0.0, 1.9, 135.0) == ""
    assert energy.check_trace(times[:5], [40.0] * 5, [0.001] * 5, 0.0, 0.4, 135.0).startswith("too_few")
    gappy = times[:10] + [t + 2.0 for t in times[10:]]
    assert energy.check_trace(gappy, [40.0] * 20, [0.001] * 20, 0.0, gappy[-1], 135.0).startswith("gap")
    assert energy.check_trace(times, [40.0] * 20, [0.001] * 19 + [0.2], 0.0, 1.9, 135.0).startswith("slow_query")
