"""RADIO v2.5-L (F2G-Pose's frozen backbone) as a TensorRT FP16 engine.

The stage table of pose-perf (Colab T4, FP32) shows RADIO is 88 of the 165 ms per object
(53 %). RADIO is frozen and is a plain ViT-L (matmuls, softmax, LayerNorm, GELU), so it can be
compiled once into a TensorRT engine running in FP16 on the Tensor Cores. DGCNN and the MoE
transformer (custom CUDA ops, data-dependent expert routing) stay in PyTorch.

What F2G-Pose calls is radio.forward_intermediates(roi_rgb, indices=[8, 16, 23]), and it only
uses the three spatial maps (B, 1024, 21, 21). Pipeline:

  1. export: a wrapper returning just those three maps -> ONNX (opset 17, so LayerNorm stays one
     op that TensorRT keeps accurate), batch size dynamic, input 3x336x336;
  2. build: TensorRT FP16 engine, cached in models/F2G-Pose/weights/trt/, one per GPU model,
     TensorRT version and maximum batch size (an engine only runs where it was built);
  3. check: TensorRT vs PyTorch features on real objects (cosine similarity, max error);
  4. swap: radio_encoder.forward_intermediates is replaced by the engine (same CUDA stream, no
     copy), and the PyTorch RADIO weights are moved off the GPU.

Requires the tensorrt Python package (scripts/install_f2g.sh with F2G_TENSORRT=1).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT

TRT_DIR = PROJECT_ROOT / "models" / "F2G-Pose" / "weights" / "trt"
INDICES = (8, 16, 23)  # RADIO layers F2G-Pose uses (model.py: forward_intermediates(roi_rgb, indices=[8, 16, 23]))
INPUT = "rgb"
OUTPUTS = ("layer8", "layer16", "layer23")


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")


class RadioIntermediates:
    """torch.nn.Module wrapper: image -> the three intermediate feature maps F2G-Pose uses."""

    @staticmethod
    def build(radio):
        import torch

        class _Wrapper(torch.nn.Module):
            def __init__(self, radio):
                super().__init__()
                self.radio = radio

            def forward(self, x):
                feats = self.radio.forward_intermediates(x, indices=list(INDICES), intermediates_only=True)
                return tuple(feats)

        return _Wrapper(radio).eval()


def export_onnx(radio, path: Path, image_size: int = 336, device="cuda:0") -> Path:
    """RADIO -> ONNX, batch dimension dynamic. Skipped if the file exists."""
    import torch

    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = RadioIntermediates.build(radio)
    dtype = next(radio.parameters()).dtype
    dummy = torch.rand(1, 3, image_size, image_size, device=device, dtype=dtype)
    tmp = path.with_suffix(".tmp.onnx")
    import inspect

    extra = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}  # TorchScript exporter
    with torch.no_grad():  # not inference_mode: the ONNX exporter cannot trace inference tensors
        torch.onnx.export(
            wrapper, (dummy,), str(tmp), opset_version=17, do_constant_folding=True,
            input_names=[INPUT], output_names=list(OUTPUTS),
            dynamic_axes={INPUT: {0: "batch"}, **{o: {0: "batch"} for o in OUTPUTS}}, **extra,
        )
    tmp.rename(path)
    return path


def build_engine(onnx_path: Path, engine_path: Path, image_size: int = 336, max_batch: int = 1,
                 workspace_gb: float = 4.0, fp16: bool = True) -> Path:
    """ONNX -> serialized TensorRT engine (FP16). Skipped if the engine exists."""
    import tensorrt as trt

    if engine_path.exists():
        return engine_path
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # TensorRT 10: explicit batch is the only mode
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse {onnx_path}:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    shape = (3, image_size, image_size)
    profile.set_shape(INPUT, (1, *shape), (1, *shape), (max_batch, *shape))  # optimized for batch 1 (streaming)
    config.add_optimization_profile(profile)
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed (see the TensorRT messages above)")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    print(f"[radio-trt] engine built in {time.perf_counter() - t0:.0f} s -> {engine_path.name}")
    return engine_path


class TRTRadio:
    """Drop-in replacement for radio_encoder.forward_intermediates, backed by the engine."""

    def __init__(self, engine_path: Path, device):
        import tensorrt as trt
        import torch

        self.torch, self.device = torch, torch.device(device)
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not load {engine_path} (built on another GPU or TensorRT version?)")
        self.context = self.engine.create_execution_context()
        to_torch = {trt.float32: torch.float32, trt.float16: torch.float16}
        self.in_dtype = to_torch[self.engine.get_tensor_dtype(INPUT)]
        self.out_dtype = {o: to_torch[self.engine.get_tensor_dtype(o)] for o in OUTPUTS}
        self.max_batch = self.engine.get_tensor_profile_shape(INPUT, 0)[2][0]

    def forward_intermediates(self, x, indices=None, **_):
        torch = self.torch
        if indices is not None and tuple(indices) != INDICES:
            raise ValueError(f"engine was built for RADIO layers {INDICES}, asked for {tuple(indices)}")
        if x.shape[0] > self.max_batch:  # bigger batches (accuracy evaluation) are split into engine-sized chunks
            parts = [self.forward_intermediates(c)[1] for c in torch.split(x, self.max_batch)]
            return None, [torch.cat([p[i] for p in parts]) for i in range(len(OUTPUTS))]
        x = x.to(self.device, self.in_dtype).contiguous()
        self.context.set_input_shape(INPUT, tuple(x.shape))
        self.context.set_tensor_address(INPUT, x.data_ptr())
        outs = []
        for name in OUTPUTS:
            out = torch.empty(tuple(self.context.get_tensor_shape(name)), dtype=self.out_dtype[name], device=self.device)
            self.context.set_tensor_address(name, out.data_ptr())
            outs.append(out)
        # same stream as PyTorch: ordering with the rest of the network is kept, no synchronisation
        if not self.context.execute_async_v3(torch.cuda.current_stream(self.device).cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return None, [o.float() for o in outs]


def compare(radio_pt, radio_trt: TRTRadio, observations, device) -> dict:
    """Per-layer cosine similarity and max abs error, TensorRT vs PyTorch, on real objects."""
    import torch

    cos, err = {o: [] for o in OUTPUTS}, {o: 0.0 for o in OUTPUTS}
    with torch.inference_mode():
        for obs in observations:
            x = torch.from_numpy(np.ascontiguousarray(obs.rgb)).unsqueeze(0).to(device)
            _, ref = radio_pt.forward_intermediates(x, indices=list(INDICES))
            _, got = radio_trt.forward_intermediates(x, indices=list(INDICES))
            for name, a, b in zip(OUTPUTS, ref, got):
                a, b = a.float().flatten(), b.float().flatten()
                cos[name].append(float(torch.nn.functional.cosine_similarity(a, b, dim=0)))
                err[name] = max(err[name], float((a - b).abs().max()))
    return {name: {"cosine_min": min(cos[name]), "cosine_mean": float(np.mean(cos[name])), "max_abs_err": err[name]} for name in OUTPUTS}


def enable(est, max_batch: int = 1, check_observations=None, workspace_gb: float = 4.0) -> dict:
    """Swap the estimator's RADIO for a TensorRT FP16 engine (exported / built / cached as needed)."""
    import tensorrt as trt
    import torch

    radio = est.model.base_model.radio_encoder
    image_size = est.config.get("image_size", 336)
    gpu = _slug(torch.cuda.get_device_name(est.device))
    onnx_path = TRT_DIR / f"radio-v2.5-l_{image_size}.onnx"
    engine_path = TRT_DIR / f"radio-v2.5-l_{image_size}_fp16_b{max_batch}_{gpu}_trt{trt.__version__}.engine"
    t0 = time.perf_counter()
    export_onnx(radio, onnx_path, image_size, est.device)
    build_engine(onnx_path, engine_path, image_size, max_batch, workspace_gb)
    runner = TRTRadio(engine_path, est.device)
    info = {"radio_backend": "tensorrt-fp16", "engine": engine_path.name, "tensorrt": trt.__version__,
            "engine_ready_s": round(time.perf_counter() - t0, 1)}
    if check_observations:
        info["check"] = compare(radio, runner, check_observations, est.device)
        worst = min(v["cosine_min"] for v in info["check"].values())
        print(f"[radio-trt] TensorRT vs PyTorch features on {len(check_observations)} objects: min cosine {worst:.5f}, "
              + ", ".join(f"{k} max err {v['max_abs_err']:.3g}" for k, v in info["check"].items()))
        if worst < 0.99:
            print("[radio-trt] WARNING: features differ noticeably from PyTorch; check accuracy with pose-accuracy")
    radio.forward_intermediates = runner.forward_intermediates  # what F2G-Pose calls
    radio.to("cpu")  # free the PyTorch RADIO weights (~1.2 GB) from the GPU; the engine holds its own copy
    torch.cuda.empty_cache()
    est._radio_trt = runner
    return info
