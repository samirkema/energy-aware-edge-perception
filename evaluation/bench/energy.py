"""Energy measurement.

GPU: NVML cumulative energy counter (nvmlDeviceGetTotalEnergyConsumption, mJ, Volta+).
     A background thread also samples instantaneous power every `period` seconds; if the
     counter is not supported, energy is obtained by integrating those samples.
CPU: Linux RAPL through /sys/class/powercap (Intel, and AMD on recent kernels).
     The energy_uj files are root-only on most distros:  sudo chmod a+r .../energy_uj

On macOS neither is available: energy columns are reported as NaN.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

NAN = float("nan")


# --------------------------------------------------------------------------- GPU (NVML)
class NvmlMeter:
    def __init__(self, index: int = 0, period: float = 0.01):
        self.available = False
        self.name = None
        self.period = period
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

    def _power_w(self) -> float:
        return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1e3

    def _sample(self):
        while not self._stop.is_set():
            self._samples.append((time.perf_counter(), self._power_w()))
            time.sleep(self.period)

    def start(self):
        self._samples, self._stop = [], threading.Event()
        self._e0 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.has_counter else None
        self._temp0 = self.temperature()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        e1 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.has_counter else None
        self._stop.set()
        self._thread.join()
        s = self._samples
        watts = [w for _, w in s]
        if self.has_counter:
            energy = (e1 - self._e0) / 1e3
        elif len(s) > 1:  # trapezoidal integration of the power trace
            energy = sum((t2 - t1) * (w1 + w2) / 2 for (t1, w1), (t2, w2) in zip(s, s[1:]))
        else:
            energy = NAN
        return {
            "gpu_energy_J": energy,
            "gpu_power_avg_W": sum(watts) / len(watts) if watts else NAN,
            "gpu_power_max_W": max(watts) if watts else NAN,
            "gpu_temp_start_C": self._temp0,
            "gpu_temp_end_C": self.temperature(),
            "gpu_energy_source": "nvml_counter" if self.has_counter else "nvml_power_integral",
        }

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
        return {
            "gpu": self.gpu.name if self.gpu and self.gpu.available else None,
            "gpu_power_limit_W": self.gpu.power_limit_w() if self.gpu and self.gpu.available else NAN,
            "cpu_rapl": bool(self.cpu.available),
        }

    def start(self):
        if self.gpu and self.gpu.available:
            self.gpu.start()
        if self.cpu.available:
            self.cpu.start()
        self._t0 = time.perf_counter()

    def stop(self) -> dict:
        out = {"window_s": time.perf_counter() - self._t0, "gpu_energy_J": NAN, "cpu_energy_J": NAN}
        if self.gpu and self.gpu.available:
            out.update(self.gpu.stop())
        if self.cpu.available:
            out.update(self.cpu.stop())
        return out
