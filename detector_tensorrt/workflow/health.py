import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import threading
import time

from .common import check_clock, clocks, compare_clocks, write_csv, write_json
from .energy_check import summarize, take_sample


def gpu_info():
    import torch
    import tensorrt as trt
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Check the NVIDIA driver and the selected .venv.')
    if torch.cuda.device_count() != 1 or os.environ.get('CUDA_VISIBLE_DEVICES', '') not in ('', '0'):
        raise RuntimeError('This package expects one visible NVIDIA GPU with no device remapping.')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.synchronize()
    if trt.__version__ != '10.9.0.34':
        raise RuntimeError(f'Expected TensorRT 10.9.0.34, got {trt.__version__}')
    logger = trt.Logger(trt.Logger.WARNING)
    with trt.Builder(logger) as builder:
        if builder is None:
            raise RuntimeError('TensorRT builder initialization failed')
    return {'gpu': torch.cuda.get_device_name(0), 'capability': torch.cuda.get_device_capability(0),
            'vram_bytes': torch.cuda.get_device_properties(0).total_memory,
            'torch': torch.__version__, 'cuda': torch.version.cuda, 'tensorrt': trt.__version__,
            'tf32_matmul': False, 'tf32_cudnn': False}


def doctor(out):
    print('Checking clocks for 10 seconds, then CUDA and TensorRT...', flush=True)
    result = {'platform': platform.platform(), 'python': sys.version,
              'wsl': 'microsoft' in platform.release().lower(), 'clock': check_clock(10)}
    write_json(out/'health.json', result)
    if not result['clock']['consistent']:
        raise RuntimeError('Clock disagreement exceeds 1%. Do not benchmark yet; see docs/ubuntu.md.')
    result.update(gpu_info())
    result['packages'] = {p: importlib.metadata.version(p) for p in
                          ('torch', 'torchvision', 'ultralytics', 'numpy', 'pycocotools', 'nvidia-ml-py')}
    (out/'nvidia-smi.txt').write_text(subprocess.check_output(['nvidia-smi'], text=True), encoding='utf-8')
    (out/'packages.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
    write_json(out/'health.json', result)
    print(json.dumps(result, indent=2), flush=True)


class PowerTrace:
    """Record both NVML methods. Reject missing, inconsistent or grossly invalid data."""
    def __init__(self):
        self.samples = []
        self.error = None
        self.nv = None
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.nv = nv
            self.handle = nv.nvmlDeviceGetHandleByIndex(0)
            self.uuid = nv.nvmlDeviceGetUUID(self.handle)
            if isinstance(self.uuid, bytes):
                self.uuid = self.uuid.decode()
        except Exception as exc:
            self.error = str(exc)

    def start(self):
        if self.error:
            return
        self.origin = time.perf_counter()
        self.stop_event = threading.Event()
        self.samples.append(take_sample(self.nv, self.handle, self.origin))
        def sample_loop():
            while not self.stop_event.wait(.1):
                try:
                    self.samples.append(take_sample(self.nv, self.handle, self.origin))
                except Exception as exc:
                    self.error = str(exc)
                    return
        self.thread = threading.Thread(target=sample_loop, daemon=True)
        self.thread.start()

    def stop(self, out, frame_count, clock_check):
        if hasattr(self, 'thread'):
            self.stop_event.set()
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                self.error = 'NVML query did not finish within five seconds'
            else:
                self.samples.append(take_sample(self.nv, self.handle, self.origin))
        if self.samples:
            write_csv(out/'power_trace.csv', self.samples)
        result = summarize(self.samples, frames=frame_count)
        if self.error:
            result['issues'].append(self.error)
        if not clock_check['consistent']:
            result['issues'].append('Clock consistency check failed')
        if result['counter_J'] is None or result['power_integral_J'] is None:
            result['issues'].append('Both counter and power integration are required by this conservative protocol')
        result['status'] = 'REVIEW' if result['issues'] else 'INTERNAL_AGREEMENT_ONLY'
        result['gpu_uuid'] = getattr(self, 'uuid', None)
        accepted = result['status'] == 'INTERNAL_AGREEMENT_ONLY'
        result['gpu_J_per_frame'] = result['power_integral_J']/frame_count if accepted else None
        result['scope'] = 'whole GPU, no idle subtraction; internal consistency is not absolute sensor calibration'
        write_json(out/'energy.json', result)
        if self.nv and not (hasattr(self, 'thread') and self.thread.is_alive()):
            self.nv.nvmlShutdown()
        return result
