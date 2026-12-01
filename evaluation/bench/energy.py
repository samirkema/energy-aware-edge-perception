"""Energy measurement.

GPU: NVML power samples, integrated over the measurement window (trapezoidal rule).
     A background thread samples the board power every `period` seconds; the trace is kept and
     can be saved per run (`EnergySession.stop(trace_path=...)`).
     The NVML cumulative energy counter (nvmlDeviceGetTotalEnergyConsumption, mJ, Volta+) is
     read too, but only as a cross-check: on the RTX 5060 laptop under WSL2 its deltas implied
     78-6,177 W on a 92 W GPU (results yolo/, 2026-11-28), so it is never the reported value.
CPU: Linux RAPL through /sys/class/powercap (Intel, and AMD on recent kernels).
     The energy_uj files are root-only on most distros:  sudo chmod a+r .../energy_uj

Validity checks on every GPU trace (the energy is NaN if one fails, the trace is kept):
  - at least MIN_SAMPLES samples;
  - no gap longer than MAX_GAP_S between two samples (or at the window edges);
  - no query slower than MAX_QUERY_S;
  - no sample above SPIKE_FACTOR x the enforced power limit (500 W if the limit is unknown).
The counter check (|counter / integral - 1| <= COUNTER_TOLERANCE) is reported in
`gpu_energy_check` but does not invalidate the integral.

On macOS neither meter is available: energy columns are reported as NaN.
"""

from __future__ import annotations

import csv
import math
import statistics as st
import threading
import time
from pathlib import Path

NAN = float("nan")

MIN_SAMPLES = 10
MAX_GAP_S = 1.0
MAX_QUERY_S = 0.1
SPIKE_FACTOR = 1.5
DEFAULT_SPIKE_W = 500.0
COUNTER_TOLERANCE = 0.20
SHORT_WINDOW_S = 10.0  # NVML power is often a ~1 s average: short windows blur the edges
NVML_FI_DEV_POWER_INSTANT = 186  # field id of the instantaneous power (driver >= 530)


def integrate(trace: list[tuple[float, float]], t_start: float, t_end: float) -> float:
    """Trapezoidal integral (J) of (time_s, power_W) samples over [t_start, t_end].

    The first and last samples are held constant out to the window edges."""
    pts = [(t, w) for t, w in trace if t_start <= t <= t_end]
    if not pts:
        return NAN
    energy = (pts[0][0] - t_start) * pts[0][1] + (t_end - pts[-1][0]) * pts[-1][1]
    energy += sum((t2 - t1) * (w1 + w2) / 2 for (t1, w1), (t2, w2) in zip(pts, pts[1:]))
    return energy


def check_trace(times: list[float], watts: list[float], query_s: list[float],
                t_start: float, t_end: float, spike_w: float) -> str:
    """Return "" if the trace is usable, otherwise the reason it is not."""
    if len(times) < MIN_SAMPLES:
        return f"too_few_samples({len(times)})"
    edges = [times[0] - t_start, t_end - times[-1]]
    gap = max([b - a for a, b in zip(times, times[1:])] + edges)
    if gap > MAX_GAP_S:
        return f"gap({gap:.2f}s)"
    slow = max(query_s)
    if slow > MAX_QUERY_S:
        return f"slow_query({slow * 1e3:.0f}ms)"
    peak = max(watts)
    if peak > spike_w or min(watts) < 0:
        return f"spike({peak:.0f}W)"
    return ""


# --------------------------------------------------------------------------- GPU (NVML)
class NvmlMeter:
    def __init__(self, index: int = 0, period: float = 0.02):
        self.available = False
        self.name = None
        self.period = period
        self.trace: list[tuple[float, float, float]] = []  # (t_s, power_W, query_s)
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.name = pynvml.nvmlDeviceGetName(self.h)
            self.available = True
        except Exception:
            return
        try:
            self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.has_counter = True
        except Exception:
            self.has_counter = False
        self.power_source = "average"
        try:  # instantaneous power if the driver exposes it, else the (often 1 s averaged) usage
            if self._instant_w() > 0:
                self.power_source = "instant"
        except Exception:
            pass

    def _instant_w(self) -> float:
        v = self.nv.nvmlDeviceGetFieldValues(self.h, [NVML_FI_DEV_POWER_INSTANT])[0]
        if getattr(v, "nvmlReturn", 0) != 0:
            raise RuntimeError("instant power not supported")
        return v.value.uiVal / 1e3

    def _power_w(self) -> float:
        if self.power_source == "instant":
            return self._instant_w()
        return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1e3

    def _read_sample(self):
        q0 = time.perf_counter()
        try:
            w = self._power_w()
        except Exception:
            self._errors += 1
            return
        q1 = time.perf_counter()
        self.trace.append(((q0 + q1) / 2, w, q1 - q0))

    def _sample(self):
        while not self._stop.is_set():
            self._read_sample()
            self._stop.wait(self.period)

    def _counter_j(self) -> float:
        try:
            return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1e3
        except Exception:
            return NAN

    def start(self):
        self.trace, self._errors, self._stop = [], 0, threading.Event()
        self._temp0 = self.temperature()
        self._e0 = self._counter_j() if self.has_counter else NAN
        self._t0 = time.perf_counter()
        self._read_sample()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        t1 = time.perf_counter()
        e1 = self._counter_j() if self.has_counter else NAN
        self._stop.set()
        self._thread.join()
        self._read_sample()  # one sample at (or just after) the end of the window
        t0 = self._t0
        times = [t for t, _, _ in self.trace]
        watts = [w for _, w, _ in self.trace]
        query = [q for _, _, q in self.trace]
        limit = self.power_limit_w()
        spike_w = SPIKE_FACTOR * limit if not math.isnan(limit) else DEFAULT_SPIKE_W
        # the last sample may land a few ms after t1: allow it, the integral is cut at t1
        inside = [(t, w) for t, w in zip(times, watts) if t <= t1 + MAX_QUERY_S]
        problem = check_trace(times, watts, query, t0, t1, spike_w) if self.trace else "no_samples"
        if self._errors:
            problem = problem or f"query_errors({self._errors})"
        energy = NAN if problem else integrate([(min(t, t1), w) for t, w in inside], t0, t1)

        counter = e1 - self._e0 if self.has_counter else NAN
        if problem:
            check = f"trace_invalid:{problem}"
        elif math.isnan(counter):
            check = "no_counter"
        elif energy > 0 and abs(counter / energy - 1) <= COUNTER_TOLERANCE:
            check = "ok"
        else:
            check = "counter_disagrees"
        window = t1 - t0
        dts = [b - a for a, b in zip(times, times[1:])]
        if problem or check == "counter_disagrees" or window < SHORT_WINDOW_S:
            note = f"window {window:.1f} s < {SHORT_WINDOW_S:.0f} s" if window < SHORT_WINDOW_S else ""
            print(f"[energy] GPU check: {check}" + (f" ({note})" if note else ""), flush=True)
        return {
            "gpu_energy_J": energy,
            "gpu_energy_counter_J": counter,
            "gpu_energy_counter_ratio": counter / energy if energy and not math.isnan(energy) and not math.isnan(counter) else NAN,
            "gpu_energy_check": check,
            "gpu_power_avg_W": energy / window if window > 0 and not math.isnan(energy) else NAN,
            "gpu_power_max_W": max(watts) if watts else NAN,
            "gpu_power_samples": len(self.trace),
            "gpu_power_period_ms": st.median(dts) * 1e3 if dts else NAN,
            "gpu_power_max_query_ms": max(query) * 1e3 if query else NAN,
            "gpu_power_source": self.power_source,
            "gpu_temp_start_C": self._temp0,
            "gpu_temp_end_C": self.temperature(),
            "gpu_energy_source": "nvml_power_integral",
        }

    def save_trace(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "power_W", "query_ms"])
            for t, p, q in self.trace:
                w.writerow([f"{t - self._t0:.6f}", f"{p:.3f}", f"{q * 1e3:.3f}"])

    def temperature(self) -> float:
        try:
            return float(self.nv.nvmlDeviceGetTemperature(self.h, self.nv.NVML_TEMPERATURE_GPU))
        except Exception:
            return NAN

    def power_limit_w(self) -> float:
        try:
            return self.nv.nvmlDeviceGetEnforcedPowerLimit(self.h) / 1e3
        except Exception:
            return NAN


# --------------------------------------------------------------------------- CPU (RAPL)
class RaplMeter:
    ROOT = Path("/sys/class/powercap")

    def __init__(self):
        self.domains = []  # (energy_uj path, max range)
        if not self.ROOT.exists():
            self.available = False
            return
        for d in sorted(self.ROOT.glob("*-rapl:*")):
            name = (d / "name").read_text().strip() if (d / "name").exists() else ""
            if name.startswith("package") and d.name.count(":") == 1:
                f = d / "energy_uj"
                try:
                    f.read_text()
                    rng = int((d / "max_energy_range_uj").read_text())
                    self.domains.append((f, rng))
                except PermissionError:
                    print(f"[energy] RAPL {f} not readable: sudo chmod a+r {f}")
        self.available = bool(self.domains)

    def _read(self):
        return [int(f.read_text()) for f, _ in self.domains]

    def start(self):
        self._e0 = self._read()

    def stop(self) -> dict:
        e1 = self._read()
        total = 0
        for (_, rng), a, b in zip(self.domains, self._e0, e1):
            total += b - a if b >= a else b + rng - a  # counter wrap-around
        return {"cpu_energy_J": total / 1e6}


# --------------------------------------------------------------------------- session
class EnergySession:
    """Start/stop all available meters around a measurement window."""

    def __init__(self, device: str):
        idx = int(device.split(":")[1]) if device.startswith("cuda:") else 0
        self.gpu = NvmlMeter(idx) if device.startswith("cuda") else None
        self.cpu = RaplMeter()

    @property
    def sources(self) -> dict:
        gpu = self.gpu if self.gpu and self.gpu.available else None
        return {
            "gpu": gpu.name if gpu else None,
            "gpu_power_limit_W": gpu.power_limit_w() if gpu else NAN,
            "gpu_energy_method": "nvml_power_integral" if gpu else None,
            "gpu_power_source": gpu.power_source if gpu else None,
            "gpu_energy_counter": bool(gpu and gpu.has_counter),
            "cpu_rapl": bool(self.cpu.available),
        }

    def start(self):
        if self.gpu and self.gpu.available:
            self.gpu.start()
        if self.cpu.available:
            self.cpu.start()
        self._t0 = time.perf_counter()

    def stop(self, trace_path: Path | None = None) -> dict:
        """Stop the meters; if `trace_path` is given, save the GPU power trace there (CSV)."""
        out = {"window_s": time.perf_counter() - self._t0, "gpu_energy_J": NAN, "cpu_energy_J": NAN}
        if self.gpu and self.gpu.available:
            out.update(self.gpu.stop())
            if trace_path is not None:
                self.gpu.save_trace(Path(trace_path))
        if self.cpu.available:
            out.update(self.cpu.stop())
        return out
