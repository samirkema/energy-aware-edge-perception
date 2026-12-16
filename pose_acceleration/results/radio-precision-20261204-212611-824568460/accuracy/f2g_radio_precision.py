"""O1: reduced-precision RADIO TensorRT engines (TF32, FP16, mixed FP16) and the AUC50 decision rule.

The validated FP32 batch engine and its scripts are not modified; engines go to a separate cache.
Decision rule (fixed before any run): accept a precision only if class-mean AUC50 on the 186-object
subset drops by at most MARGIN_PP percentage points from the FP32 original, with zero exclusions.
MARGIN_PP = 0.2 is the gap the F2G-Pose authors call "marginal" (top-2 vs top-4 routing, +0.2 IoU50).
"""
import hashlib
import json
from pathlib import Path

MODES = ('tf32', 'fp16', 'mixed')
MARGIN_PP = 0.2
PROFILE_BATCHES = (1, 4, 6)
WORKSPACE_GB = 2.0


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def precision_identity(base, assets, mode, script_dir):
    if mode not in MODES:
        raise ValueError('Unknown precision mode: ' + repr(mode))
    if base.get('mode') != 'fp32' or base.get('tf32') is not False or base.get('batch') != 1:
        raise ValueError('Require the validated FP32/TF32-off export as the source')
    return dict(schema=1, kind='radio_precision', base_identity=base, export_sha256=assets, mode=mode,
                profile_batches=list(PROFILE_BATCHES), workspace_gb=WORKSPACE_GB,
                scripts={n: digest(Path(script_dir) / n) for n in ('f2g_radio_precision.py', 'build_f2g_radio_precision.py')})


def cache_key(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]


def keep_fp32(layer, trt):
    """Layers kept in FP32 in 'mixed' mode: normalization, softmax, reductions, pow/div/sqrt.

    Only float tensors are pinned: shape arithmetic on integer tensors must keep its type.
    """
    if layer.num_outputs < 1 or layer.get_output(0).dtype not in (trt.float32, trt.float16):
        return False
    kind = layer.type
    if kind in (trt.LayerType.NORMALIZATION, trt.LayerType.SOFTMAX, trt.LayerType.REDUCE):
        return True
    if kind == trt.LayerType.ELEMENTWISE:
        return getattr(layer, 'op', None) in (trt.ElementWiseOperation.POW, trt.ElementWiseOperation.DIV)
    if kind == trt.LayerType.UNARY:
        return getattr(layer, 'op', None) == trt.UnaryOperation.SQRT
    return False


def configure_precision(config, network, mode, trt):
    """Set builder flags for a mode; returns the number of layers pinned to FP32 (mixed only)."""
    config.clear_flag(trt.BuilderFlag.TF32)
    config.clear_flag(trt.BuilderFlag.FP16)
    if mode == 'tf32':
        config.set_flag(trt.BuilderFlag.TF32)
        return 0
    config.set_flag(trt.BuilderFlag.FP16)
    if mode == 'fp16':
        return 0
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    pinned = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if keep_fp32(layer, trt):
            layer.precision = trt.float32
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
            pinned += 1
    return pinned


def build_precision_engine(onnx_path, engine_path, size, trt, mode):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if network.num_inputs != 1 or network.get_input(0).name != 'rgb' or tuple(network.get_input(0).shape) != (-1, 3, size, size):
        raise ValueError('Require the dynamic-batch rgb ONNX input')
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(WORKSPACE_GB * 2**30))
    pinned = configure_precision(config, network, mode, trt)
    profile = builder.create_optimization_profile()
    shapes = tuple((b, 3, size, size) for b in PROFILE_BATCHES)
    profile.set_shape('rgb', *shapes)  # TRT 10.9 may return None on success
    if tuple(tuple(v) for v in profile.get_shape('rgb')) != shapes:
        raise RuntimeError('TensorRT rejected the batch 1/4/6 profile')
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError('Could not add TensorRT batch profile')
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f'{mode} engine build failed; see the builder log')
    temporary = Path(engine_path).with_suffix('.tmp.engine')
    temporary.write_bytes(bytes(serialized))
    temporary.replace(engine_path)
    return pinned


def checked_precision_engine(build_status_path):
    """Return (engine path, report) after verifying the published engine and its identity."""
    report = json.loads(Path(build_status_path).read_text())
    if report.get('status') != 'ENGINE_READY_ACCURACY_PENDING':
        raise ValueError('Precision engine build did not complete: ' + str(build_status_path))
    cache = Path(report['cache'])
    if cache.is_symlink() or json.loads((cache / 'identity.json').read_text()) != report['identity']:
        raise ValueError('Precision cache identity changed')
    engine = cache / 'radio.engine'
    if engine.is_symlink() or digest(engine) != report['engine_sha256'] \
            or json.loads((cache / 'engine.json').read_text()) != dict(engine_sha256=report['engine_sha256']):
        raise ValueError('Precision engine missing/changed')
    return engine, report


def decide(original_auc, candidate_auc, evaluated, excluded, margin=MARGIN_PP):
    drop = original_auc - candidate_auc
    accepted = excluded == 0 and evaluated == 186 and drop <= margin + 1e-12
    return dict(original_auc50_percent=original_auc, candidate_auc50_percent=candidate_auc,
                drop_percentage_points=drop, margin_percentage_points=margin,
                evaluated=evaluated, excluded=excluded, decision='ACCEPT' if accepted else 'REJECT')
