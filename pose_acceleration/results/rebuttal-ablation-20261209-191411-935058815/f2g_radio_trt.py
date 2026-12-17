"""Integrate the teammate's validated RADIO export with reversible TRT execution.

The exported teammate source is read, not edited. Only eager-attn ONNX is used;
ONNX Runtime checks it on real captured crops on every run, including cache hits.
TensorRT builds locally for batch 1. FP16 is confined to RADIO; TF32 is disabled.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import ModuleType

from profile_f2g_original import digest, write_json

REVISION = "0f0df79dba96d814539da94820a08fd34e6ea0c1"
INDICES = (8, 16, 23)
OUTPUTS = ("layer8", "layer16", "layer23")
_ABSENT = object()


@contextmanager
def replace_method(obj, name, replacement):
    previous = vars(obj).get(name, _ABSENT)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        if previous is _ABSENT:
            delattr(obj, name)
        else:
            setattr(obj, name, previous)


def source_files(source):
    source = Path(source).expanduser().resolve()
    module = source / "evaluation/bench/pose_trt.py"
    revision = source.parent / "commit.txt"
    if not module.is_file() or not revision.is_file():
        raise RuntimeError("Use the exported source directory from f2g_command.md step 14")
    if revision.read_text().strip() != REVISION:
        raise RuntimeError("Unexpected teammate revision; inspect the new source before integrating it")
    return source, module


def preflight(source):
    source_files(source)
    try:
        import tensorrt as trt
        import onnx
        import onnxruntime
    except (ImportError, OSError) as exc:
        raise RuntimeError("Missing RADIO dependencies/libraries: run f2g_command.md step 15 setup first") from exc
    if trt.__version__.split('.')[0] != '10':
        raise RuntimeError("This integration targets TensorRT 10.x; use the existing 10.9 SDK")
    return dict(tensorrt=trt.__version__, onnx=onnx.__version__, onnxruntime=onnxruntime.__version__)


def load_teammate(source):
    source, path = source_files(source)
    package_name = "_f2g_teammate_" + digest(path)[:12]
    name = package_name + ".pose_trt"
    if name not in sys.modules:
        package = ModuleType(package_name)
        package.__path__ = [str(path.parent)]
        package.PROJECT_ROOT = source
        sys.modules[package_name] = package
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def feature_check(reference, actual, min_cosine, max_relative_l2):
    """Validate every layer's shape, finite values, direction and magnitude."""
    import numpy as np
    if len(reference) != 3 or len(actual) != 3:
        raise ValueError("Expected exactly three RADIO feature maps")
    report = {}
    for name, ref, got in zip(OUTPUTS, reference, actual):
        a, b = np.asarray(ref), np.asarray(got)
        if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
            report[name] = dict(passed=False, reason="shape mismatch, empty or nonfinite features")
            continue
        a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        cosine = float(np.dot(a, b) / (na * nb)) if na and nb else float(na == nb)
        relative = float(np.linalg.norm(a-b) / max(na, 1e-30))
        report[name] = dict(passed=bool(cosine >= min_cosine and relative <= max_relative_l2),
                            cosine=cosine, relative_l2=relative, max_abs=float(np.max(np.abs(a-b))))
    return dict(passed=all(v['passed'] for v in report.values()), layers=report,
                min_cosine=min_cosine, max_relative_l2=max_relative_l2)


def build_engine(teammate, onnx_path, path, image_size, workspace_gb, mode):
    """Teammate's batch-1 build, with TF32 off and atomic engine publication."""
    import tensorrt as trt
    if path.is_file():
        return
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * 2**30))
    config.clear_flag(trt.BuilderFlag.TF32)
    if mode in ("fp16", "mixed"):
        config.set_flag(trt.BuilderFlag.FP16)
    if mode == "mixed":
        teammate._keep_fp32(network, trt)
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    profile = builder.create_optimization_profile()
    shape = (1, 3, image_size, image_size)
    # TensorRT 10.9's Python setter returns None on success and raises on error.
    # Validate the stored shapes/profile instead of testing the setter's return.
    profile.set_shape("rgb", shape, shape, shape)
    if tuple(tuple(dims) for dims in profile.get_shape("rgb")) != (shape, shape, shape) or not profile:
        raise RuntimeError("TensorRT rejected the batch-1 input profile")
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("TensorRT could not add the batch-1 input profile")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT RADIO build failed; see builder diagnostics")
    temporary = path.with_suffix('.tmp.engine')
    temporary.write_bytes(bytes(serialized))
    temporary.replace(path)


class RadioRunner:
    """Teammate's same-stream runtime, restricted to the validated batch-1 API."""
    def __init__(self, path, device, image_size):
        import tensorrt as trt
        import torch
        self.torch, self.device, self.image_size = torch, torch.device(device), image_size
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)  # keep runtime alive with engine/context
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError("Cannot deserialize RADIO engine on this GPU/runtime")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Cannot allocate TensorRT execution context")
        names = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
        if names != {"rgb", *OUTPUTS}:
            raise RuntimeError("Unexpected TensorRT engine input/output interface")
        dtype = {trt.float32: torch.float32, trt.float16: torch.float16}
        self.input_dtype = dtype[self.engine.get_tensor_dtype("rgb")]
        self.output_dtypes = {name: dtype[self.engine.get_tensor_dtype(name)] for name in OUTPUTS}
        self.bindings = None

    def forward_intermediates(self, x, indices=None, intermediates_only=False, **kwargs):
        torch = self.torch
        if kwargs or (indices is not None and tuple(indices) != INDICES):
            raise ValueError("Unsupported RADIO feature request; only layers 8,16,23 are exported")
        if tuple(x.shape) != (1, 3, self.image_size, self.image_size) or x.device != self.device:
            raise ValueError("RADIO engine requires the validated batch-1 crop on its CUDA device")
        x = x.to(dtype=self.input_dtype).contiguous()
        if not self.context.set_input_shape("rgb", tuple(x.shape)):
            raise RuntimeError("TensorRT input shape rejected")
        if not self.context.set_tensor_address("rgb", x.data_ptr()):
            raise RuntimeError("TensorRT input binding rejected")
        outs = []
        for name in OUTPUTS:
            shape = tuple(self.context.get_tensor_shape(name))
            if len(shape) != 4 or any(size <= 0 for size in shape):
                raise RuntimeError("Invalid RADIO output shape: " + str(shape))
            out = torch.empty(shape, dtype=self.output_dtypes[name], device=self.device)
            if not self.context.set_tensor_address(name, out.data_ptr()):
                raise RuntimeError("TensorRT output binding rejected")
            outs.append(out)
        stream = torch.cuda.current_stream(self.device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        # Keep bound allocations alive through asynchronous execution. Inference
        # uses this same stream; the enclosing benchmark synchronizes per prediction.
        self.bindings = (x, outs)
        features = [out.float() for out in outs]
        return features if intermediates_only else (None, features)


@contextmanager
def radio_context(radio, engine_path, device, image_size, torch):
    """Unload PyTorch RADIO for TRT passes; restore exactly on success/failure."""
    torch.cuda.synchronize(device)
    runner = None
    try:
        radio.to('cpu')
        torch.cuda.empty_cache()
        runner = RadioRunner(engine_path, device, image_size)
        with replace_method(radio, 'forward_intermediates', runner.forward_intermediates):
            yield runner
    finally:
        torch.cuda.synchronize(device)
        runner = None
        torch.cuda.empty_cache()
        radio.to(device)
        torch.cuda.synchronize(device)


def prepare_engine(estimator, captures, args, output, torch):
    import numpy as np
    import onnxruntime as ort
    versions = preflight(args.teammate_source)
    teammate = load_teammate(args.teammate_source)
    source, module_path = source_files(args.teammate_source)
    meta = json.loads((output / 'metadata.json').read_text())
    root = Path(args.root).expanduser().resolve()
    radio_repo = Path(args.radio_repository or root / 'third_party_local/RADIO').expanduser()
    if not radio_repo.is_absolute():
        radio_repo = root / radio_repo
    tree_hash = hashlib.sha256()
    for file in sorted(radio_repo.rglob('*.py')):
        tree_hash.update(str(file.relative_to(radio_repo)).encode())
        tree_hash.update(bytes.fromhex(digest(file)))
    identity = dict(teammate_revision=REVISION, exporter_sha256=digest(module_path),
                    integration_sha256=digest(Path(__file__)), versions=versions, torch=torch.__version__,
                    cuda=torch.version.cuda, gpu=meta['gpu'], capability=meta['capability'],
                    radio_source_sha256=tree_hash.hexdigest(),
                    weights={k: v for k, v in meta['input_hashes'].items() if k.endswith(('.pt', '.pth.tar'))},
                    image_size=estimator.config.get('image_size', 336), mode=args.radio_trt_mode,
                    workspace_gb=args.radio_workspace_gb, batch=1, tf32=False, export_variant='eager-attn')
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    cache = root / 'weights/radio-integration-cache' / key
    cache.mkdir(parents=True, exist_ok=True)
    write_json(cache / 'identity.json', identity)
    onnx_path, engine_path = cache / 'radio.onnx', cache / 'radio.engine'
    info = dict(identity=identity, source=str(source), cache=str(cache), checks={}, status='PREPARING')
    write_json(output / 'radio_setup.json', info)
    start = time.perf_counter()
    radio = estimator.model.base_model.radio_encoder
    try:
        print('Exporting/checking teammate eager-attention ONNX (CPU validation can take several minutes)...', flush=True)
        teammate.export_onnx(radio, onnx_path, identity['image_size'], estimator.device, 'eager-attn')
        session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        for seed, capture in captures.items():
            actual = session.run(list(OUTPUTS), {'rgb': np.ascontiguousarray(capture['x'], dtype=np.float32)})
            check = feature_check(capture['features'], actual, 0.999, 0.01)
            info['checks'][str(seed)] = check
            write_json(output / 'radio_setup.json', info)
            if not check['passed']:
                raise AssertionError('ONNX feature validation failed; engine build stopped')
        del session
        info['onnx_sha256'] = digest(onnx_path)
        # Build without retaining the PyTorch backbone on GPU; restore after build.
        print('Building/reusing the local TensorRT RADIO engine (FP16 mode is confined to RADIO)...', flush=True)
        torch.cuda.synchronize(estimator.device)
        try:
            radio.to('cpu')
            torch.cuda.empty_cache()
            build_engine(teammate, onnx_path, engine_path, identity['image_size'],
                         args.radio_workspace_gb, args.radio_trt_mode)
        finally:
            radio.to(estimator.device)
        info['engine_sha256'] = digest(engine_path)
        info['status'] = 'ONNX_VALIDATED_ENGINE_READY; TensorRT checks pending'
    except Exception as exc:
        info.update(status='FAILED', error=repr(exc))
        raise
    finally:
        info['setup_s'] = time.perf_counter() - start
        write_json(output / 'radio_setup.json', info)
    return engine_path
