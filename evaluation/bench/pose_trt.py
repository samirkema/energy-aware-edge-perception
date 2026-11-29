"""RADIO v2.5-L (F2G-Pose's frozen backbone) as a TensorRT engine (FP16, with FP32 where FP16 breaks).

The stage table of pose-perf (Colab T4, FP32) shows RADIO is 88 of the 165 ms per object
(53 %). RADIO is frozen and is a plain ViT-L (matmuls, softmax, LayerNorm, GELU), so it can be
compiled once into a TensorRT engine running in FP16 on the Tensor Cores. DGCNN and the MoE
transformer (custom CUDA ops, data-dependent expert routing) stay in PyTorch.

What F2G-Pose calls is radio.forward_intermediates(roi_rgb, indices=[8, 16, 23]), and it only
uses the three spatial maps (B, 1024, 21, 21). Pipeline:

  1. export: a wrapper returning just those three maps -> ONNX (opset 17, so LayerNorm stays one
     op that TensorRT keeps accurate), batch size dynamic, input 3x336x336; several export variants
     (EXPORT_VARIANTS) are tried and the first whose ONNX Runtime output matches PyTorch is kept;
  2. build: TensorRT engine, cached in models/F2G-Pose/weights/trt/, one per mode, GPU model,
     TensorRT version and maximum batch size (an engine only runs where it was built);
  3. check: TensorRT vs PyTorch features on real objects (cosine similarity, max error); the run
     stops if they differ (min cosine below 0.99 by default);
  4. swap: radio_encoder.forward_intermediates is replaced by the engine (same CUDA stream, no
     copy), and the PyTorch RADIO weights are moved off the GPU.

Precision modes (--radio-trt-mode):
  mixed  FP16 everywhere except the layers that overflow or lose too much precision in FP16:
         normalisation (LayerNorm statistics square the activations, and ViT-L activations reach
         the thousands), softmax, reductions, powers, square roots and divisions, kept in FP32.
         Default.
  fp16   everything FP16 (TensorRT's choice per layer). On a Tesla T4 (2026-11-29) this engine
         was 6.8x faster than PyTorch but dropped F2G-Pose's AUC50 from 29.6 to 18.4: not usable.
  fp32   no reduced precision: reference for the check, and a fallback.

Requires the tensorrt Python package (scripts/install_f2g.sh with F2G_TENSORRT=1).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT

TRT_DIR = PROJECT_ROOT / "models" / "F2G-Pose" / "weights" / "trt"
INDICES = (8, 16, 23)  # RADIO layers F2G-Pose uses (model.py: forward_intermediates(roi_rgb, indices=[8, 16, 23]))
INPUT = "rgb"
OUTPUTS = ("layer8", "layer16", "layer23")
MODES = ("mixed", "fp16", "fp32")
MIN_COSINE = 0.99   # below this, the engine's features are considered wrong and the run stops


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


# ONNX export variants, tried in this order; the first whose ONNX Runtime output matches PyTorch is used.
# On a Tesla T4 (2026-11-29), the engine built from the "sdpa" export (fused scaled-dot-product attention,
# constant folding) was wrong in every precision, FP32 included (feature cosine 0.75 / 0.52 / 0.45 at layers
# 8 / 16 / 23): the ONNX graph itself differed from PyTorch, so the export is now validated before TensorRT.
EXPORT_VARIANTS = {
    "eager-attn": {"fused_attn": False, "fold": True},          # attention as explicit matmul + softmax
    "eager-attn-nofold": {"fused_attn": False, "fold": False},
    "sdpa": {"fused_attn": True, "fold": True},                 # the export used on 2026-11-29
    "sdpa-nofold": {"fused_attn": True, "fold": False},
}
ONNX_DIR = PROJECT_ROOT / "models" / "F2G-Pose" / "weights" / "onnx"   # not copied to Drive (≈ 1.2 GB each)
ONNX_MIN_COSINE = 0.999   # ONNX Runtime (FP32, CPU) vs PyTorch: should be numerically the same model


def _set_fused_attn(radio, value: bool) -> dict:
    """timm attention modules have a fused_attn flag (F.scaled_dot_product_attention vs explicit matmuls)."""
    old = {}
    for name, m in radio.named_modules():
        if isinstance(getattr(m, "fused_attn", None), bool):
            old[name] = m.fused_attn
            m.fused_attn = value
    return old


def export_onnx(radio, path: Path, image_size: int = 336, device="cuda:0", variant: str = "eager-attn") -> Path:
    """RADIO -> ONNX, batch dimension dynamic. Skipped if the file exists."""
    import inspect

    import torch

    if path.exists():
        return path
    v = EXPORT_VARIANTS[variant]
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = RadioIntermediates.build(radio)
    dtype = next(radio.parameters()).dtype
    dummy = torch.rand(1, 3, image_size, image_size, device=device, dtype=dtype)
    tmp = path.with_suffix(".tmp.onnx")
    extra = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}  # TorchScript exporter
    old = _set_fused_attn(radio, v["fused_attn"])
    try:
        with torch.no_grad():  # not inference_mode: the ONNX exporter cannot trace inference tensors
            torch.onnx.export(
                wrapper, (dummy,), str(tmp), opset_version=17, do_constant_folding=v["fold"],
                input_names=[INPUT], output_names=list(OUTPUTS),
                dynamic_axes={INPUT: {0: "batch"}, **{o: {0: "batch"} for o in OUTPUTS}}, **extra,
            )
    finally:
        modules = dict(radio.named_modules())
        for name, value in old.items():
            modules[name].fused_attn = value
    tmp.rename(path)
    print(f"[radio-trt] exported {path.name} ({variant})")
    return path


def check_onnx(path: Path, radio, observations, device, n: int = 4) -> dict:
    """ONNX Runtime (CPU, FP32) vs PyTorch features on n objects."""
    import onnxruntime as ort
    import torch

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    obs = list(observations)[:n]
    ref = _features(radio.forward_intermediates, obs, device)
    got = []
    for o in obs:
        outs = sess.run(list(OUTPUTS), {INPUT: np.ascontiguousarray(o.rgb, dtype=np.float32)[None]})
        got.append([torch.from_numpy(a) for a in outs])
    return _compare_features(ref, got)


def select_onnx(radio, image_size: int, device, observations=None, variants=None) -> tuple[Path, str, dict]:
    """Export RADIO with each variant in turn until ONNX Runtime reproduces PyTorch's features.

    Returns (onnx path, variant, report). Without observations or onnxruntime, the first variant is used unchecked.
    The choice is remembered in ONNX_DIR/selected.json."""
    import json

    variants = list(variants or EXPORT_VARIANTS)
    memo = ONNX_DIR / "selected.json"
    report = {}
    if memo.exists():
        chosen = json.loads(memo.read_text()).get(str(image_size))
        if chosen in variants and (ONNX_DIR / f"radio-v2.5-l_{image_size}_{chosen}.onnx").exists():
            return ONNX_DIR / f"radio-v2.5-l_{image_size}_{chosen}.onnx", chosen, {"from": str(memo)}
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        observations = None
        print("[radio-trt] WARNING: onnxruntime not installed, the ONNX export is not checked (pip install onnxruntime)")
    for variant in variants:
        path = ONNX_DIR / f"radio-v2.5-l_{image_size}_{variant}.onnx"
        try:
            export_onnx(radio, path, image_size, device, variant)
        except Exception as e:
            report[variant] = {"error": f"{type(e).__name__}: {e}"}
            print(f"[radio-trt] export {variant} failed: {report[variant]['error'][:200]}")
            continue
        if not observations:
            return path, variant, {variant: "unchecked"}
        check = check_onnx(path, radio, observations, device)
        report[variant] = check
        w = worst_cosine(check)
        print(f"[radio-trt] ONNX {variant} vs PyTorch: min cosine {w:.5f}, "
              + ", ".join(f"{k} rel. err {c['rel_err']:.2%}" for k, c in check.items()))
        if w >= ONNX_MIN_COSINE:
            ONNX_DIR.mkdir(parents=True, exist_ok=True)
            data = json.loads(memo.read_text()) if memo.exists() else {}
            data[str(image_size)] = variant
            memo.write_text(json.dumps(data))
            return path, variant, report
        path.unlink()  # wrong: do not keep 1.2 GB around
    raise RuntimeError(f"no ONNX export of RADIO reproduces PyTorch's features: {report}")


def _keep_fp32(network, trt) -> dict:
    """Mixed mode: force the FP16-fragile layers to FP32. Returns the count per layer type."""
    LT, EW, UN = trt.LayerType, trt.ElementWiseOperation, trt.UnaryOperation
    fragile_ew = {EW.POW, EW.DIV}
    fragile_un = {UN.SQRT, UN.EXP, UN.LOG, UN.RECIP}
    counts = {}
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        t = layer.type
        keep = t in (LT.NORMALIZATION, LT.SOFTMAX, LT.REDUCE)
        if t == LT.ELEMENTWISE:
            layer.__class__ = trt.IElementWiseLayer
            keep = layer.op in fragile_ew
        elif t == LT.UNARY:
            layer.__class__ = trt.IUnaryLayer
            keep = layer.op in fragile_un
        if keep:
            layer.precision = trt.float32
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
            name = str(t).split(".")[-1]
            counts[name] = counts.get(name, 0) + 1
    return counts


def build_engine(onnx_path: Path, engine_path: Path, image_size: int = 336, max_batch: int = 1,
                 workspace_gb: float = 4.0, mode: str = "mixed") -> Path:
    """ONNX -> serialized TensorRT engine in the given precision mode. Skipped if the engine exists."""
    import tensorrt as trt

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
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
    if mode in ("mixed", "fp16"):
        config.set_flag(trt.BuilderFlag.FP16)
    if mode == "mixed":
        counts = _keep_fp32(network, trt)
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        print(f"[radio-trt] mixed precision: kept in FP32 {counts or 'nothing (no fragile layer found)'}")
        if "NORMALIZATION" not in counts and "REDUCE" not in counts:
            print("[radio-trt] WARNING: no normalisation or reduction layer found: LayerNorm may have been exported differently")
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


def _features(fn, observations, device):
    import torch

    out = []
    with torch.inference_mode():
        for obs in observations:
            x = torch.from_numpy(np.ascontiguousarray(obs.rgb)).unsqueeze(0).to(device)
            _, feats = fn(x, indices=list(INDICES))
            out.append([f.float().cpu() for f in feats])
    return out


def _compare_features(ref, got) -> dict:
    """Per layer: min / mean cosine similarity, max abs error, max abs error relative to the max |reference|."""
    import torch

    res = {}
    for k, name in enumerate(OUTPUTS):
        cos, err, scale, finite = [], 0.0, 0.0, True
        for r, g in zip(ref, got):
            a, b = r[k].flatten(), g[k].flatten()
            finite &= bool(torch.isfinite(b).all())
            b = torch.nan_to_num(b)
            cos.append(float(torch.nn.functional.cosine_similarity(a, b, dim=0)))
            err = max(err, float((a - b).abs().max()))
            scale = max(scale, float(a.abs().max()))
        res[name] = {"cosine_min": min(cos), "cosine_mean": float(np.mean(cos)), "max_abs_err": err,
                     "rel_err": err / scale if scale else math.nan, "ref_max_abs": scale, "finite": finite}
    return res


def compare(radio_pt, radio_trt: TRTRadio, observations, device) -> dict:
    """Per-layer agreement, TensorRT vs PyTorch, on real objects."""
    return _compare_features(_features(radio_pt.forward_intermediates, observations, device),
                             _features(radio_trt.forward_intermediates, observations, device))


def worst_cosine(check: dict) -> float:
    return min(v["cosine_min"] for v in check.values())


def _engine_path(est, variant: str, mode: str, max_batch: int) -> Path:
    import tensorrt as trt
    import torch

    image_size = est.config.get("image_size", 336)
    gpu = _slug(torch.cuda.get_device_name(est.device))
    return TRT_DIR / f"radio-v2.5-l_{image_size}_{variant}_{mode}_b{max_batch}_{gpu}_trt{trt.__version__}.engine"


def enable(est, max_batch: int = 1, check_observations=None, workspace_gb: float = 4.0, mode: str = "mixed",
           min_cosine: float = MIN_COSINE) -> dict:
    """Swap the estimator's RADIO for a TensorRT engine (exported / built / cached as needed).

    With check_observations, the engine's features are compared with PyTorch's first, and a
    RuntimeError is raised if the worst cosine similarity is below min_cosine (0 disables it)."""
    import tensorrt as trt
    import torch

    radio = est.model.base_model.radio_encoder
    image_size = est.config.get("image_size", 336)
    t0 = time.perf_counter()
    onnx_path, variant, onnx_report = select_onnx(radio, image_size, est.device, check_observations)
    engine_path = _engine_path(est, variant, mode, max_batch)
    build_engine(onnx_path, engine_path, image_size, max_batch, workspace_gb, mode)
    runner = TRTRadio(engine_path, est.device)
    info = {"radio_backend": f"tensorrt-{mode}", "engine": engine_path.name, "tensorrt": trt.__version__,
            "onnx_variant": variant, "onnx_check": onnx_report, "engine_ready_s": round(time.perf_counter() - t0, 1)}
    if check_observations:
        info["check"] = compare(radio, runner, check_observations, est.device)
        worst = worst_cosine(info["check"])
        print(f"[radio-trt] {mode} engine vs PyTorch features on {len(check_observations)} objects: min cosine {worst:.5f}, "
              + ", ".join(f"{k} rel. err {v['rel_err']:.2%}" for k, v in info["check"].items()))
        if min_cosine > 0 and worst < min_cosine:  # 0 (or less) disables the stop; a cosine can be negative
            raise RuntimeError(
                f"RADIO TensorRT ({mode}) features differ from PyTorch (min cosine {worst:.4f} < {min_cosine}): "
                "F2G-Pose's accuracy would drop. Run `pose-radio-check` to compare the modes, or use --radio-trt-mode fp32.")
    radio.forward_intermediates = runner.forward_intermediates  # what F2G-Pose calls
    radio.to("cpu")  # free the PyTorch RADIO weights (~1.2 GB) from the GPU; the engine holds its own copy
    torch.cuda.empty_cache()
    est._radio_trt = runner
    est._radio_trt_info = info
    return info


def diagnose(est, observations, modes=MODES, workspace_gb: float = 4.0) -> list[dict]:
    """Compare RADIO's features from PyTorch FP16 autocast and from each TensorRT mode with PyTorch FP32.

    Also times each variant (batch 1). Leaves the estimator unchanged."""
    import torch

    radio = est.model.base_model.radio_encoder
    device = est.device
    ref = _features(radio.forward_intermediates, observations, device)

    def timed(fn, n=20):
        x = torch.from_numpy(np.ascontiguousarray(observations[0].rgb)).unsqueeze(0).to(device)
        with torch.inference_mode():
            for _ in range(5):
                fn(x, indices=list(INDICES))
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(n):
                fn(x, indices=list(INDICES))
            torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) / n * 1e3

    rows = [{"variant": "pytorch-fp32", "ms": timed(radio.forward_intermediates), "check": None}]

    def autocast16(x, indices):
        with torch.autocast("cuda", dtype=torch.float16):
            return radio.forward_intermediates(x, indices=indices)

    rows.append({"variant": "pytorch-fp16-autocast", "ms": timed(autocast16),
                 "check": _compare_features(ref, _features(autocast16, observations, device))})
    image_size = est.config.get("image_size", 336)
    try:
        onnx_path, variant, report = select_onnx(radio, image_size, device, observations)
    except RuntimeError as e:
        rows.append({"variant": "onnx-export", "ms": math.nan, "error": str(e), "check": None})
        return rows
    for v, c in report.items():
        if isinstance(c, dict) and "layer8" in c:
            rows.append({"variant": f"onnxruntime-{v}", "ms": math.nan, "check": c, "untimed": True})
    for mode in modes:
        engine_path = _engine_path(est, variant, mode, 1)
        try:
            build_engine(onnx_path, engine_path, image_size, 1, workspace_gb, mode)
            runner = TRTRadio(engine_path, device)
            rows.append({"variant": f"tensorrt-{mode}", "ms": timed(runner.forward_intermediates), "engine": engine_path.name,
                         "check": _compare_features(ref, _features(runner.forward_intermediates, observations, device))})
            del runner
            torch.cuda.empty_cache()
        except Exception as e:  # report and go on with the other modes
            rows.append({"variant": f"tensorrt-{mode}", "ms": math.nan, "error": f"{type(e).__name__}: {e}", "check": None})
    return rows
