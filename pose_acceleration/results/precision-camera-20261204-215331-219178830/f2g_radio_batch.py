"""Separate FP32 RADIO batch profile/runtime; leaves the batch-1 adapter intact."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

from f2g_radio_trt import RadioRunner, INDICES, OUTPUTS, replace_method
from profile_f2g_original import digest

PROFILE_BATCHES = (1, 4, 6)


def profile_shapes(size):
    return tuple((batch, 3, size, size) for batch in PROFILE_BATCHES)


def export_hashes(cache):
    """Freeze the ONNX and any sidecars, while leaving the original cache intact."""
    hashes = {}
    for path in sorted(cache.rglob('*')):
        if path.is_symlink():
            raise ValueError('Unexpected symlink in ONNX cache')
        if path.is_file() and path.name != 'identity.json' and path.suffix != '.engine':
            hashes[path.relative_to(cache).as_posix()] = digest(path)
    if 'radio.onnx' not in hashes:
        raise ValueError('Missing checked RADIO ONNX')
    return hashes


def batch_identity(base, assets):
    if base['mode'] != 'fp32' or base['tf32'] is not False or base['batch'] != 1:
        raise ValueError('Require the successful FP32/TF32-off batch-1 export')
    return dict(schema=1, base_identity=base, export_sha256=assets,
                profile_batches=list(PROFILE_BATCHES), workspace_gb=2.0, mode='fp32', tf32=False,
                scripts={name: digest(Path(__file__).with_name(name))
                         for name in ('f2g_radio_batch.py', 'build_f2g_radio_batch.py')})


def cache_key(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]


def build_batch_engine(onnx_path, engine_path, size, trt):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if network.num_inputs != 1 or network.get_input(0).name != 'rgb' or tuple(network.get_input(0).shape) != (-1, 3, size, size):
        raise ValueError('Require the dynamic-batch rgb ONNX input')
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 2**30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.clear_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    shapes = profile_shapes(size)
    profile.set_shape('rgb', *shapes)  # TRT 10.9 may return None on success.
    if tuple(tuple(v) for v in profile.get_shape('rgb')) != shapes or not profile:
        raise RuntimeError('TensorRT rejected the batch 1/4/6 profile')
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError('Could not add TensorRT batch profile')
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError('Batch engine build failed; preserve the builder log')
    temporary = engine_path.with_suffix('.tmp.engine')
    temporary.write_bytes(bytes(serialized))
    temporary.replace(engine_path)


def checked_batch_build(report_path, root, base):
    report = json.loads(Path(report_path).read_text())
    if report.get('status') != 'ENGINE_READY_CHECKS_PENDING':
        raise ValueError('Batch build did not complete')
    source_cache = Path(report['source_cache']).resolve(strict=True)
    expected_source = (root / 'weights/radio-integration-cache' / cache_key(base)).resolve(strict=True)
    if source_cache != expected_source:
        raise ValueError('Source cache differs from validated batch-1 reference')
    identity = batch_identity(base, export_hashes(source_cache))
    if identity != report['identity']:
        raise ValueError('Batch build identity/source changed')
    cache = (root / 'weights/radio-batch-cache' / cache_key(identity)).resolve(strict=True)
    if Path(report['cache']).resolve(strict=True) != cache or cache.is_symlink():
        raise ValueError('Unexpected batch cache path')
    if json.loads((cache / 'identity.json').read_text()) != identity:
        raise ValueError('Batch cache identity changed')
    engine = cache / 'radio.engine'
    published = json.loads((cache / 'engine.json').read_text())
    if engine.is_symlink() or digest(engine) != report['engine_sha256'] or published != dict(engine_sha256=report['engine_sha256']):
        raise ValueError('Batch engine missing/changed or publication incomplete')
    return engine, report


class BatchRadioRunner(RadioRunner):
    def __init__(self, path, device, image_size):
        super().__init__(path, device, image_size)
        if tuple(self.engine.get_tensor_shape('rgb')) != (-1, 3, image_size, image_size):
            raise ValueError('Expected a dynamic batch engine, not the old batch-1 engine')
        if self.input_dtype != self.torch.float32 or any(v != self.torch.float32 for v in self.output_dtypes.values()):
            raise ValueError('Batch RADIO requires FP32 input/output')
        self.calls = 0
        self.input_shapes = {}

    def forward_intermediates(self, x, indices=None, intermediates_only=False, **kwargs):
        if kwargs or (indices is not None and tuple(indices) != INDICES):
            raise ValueError('Only RADIO layers 8,16,23 are exported')
        if (x.ndim != 4 or not 1 <= x.shape[0] <= PROFILE_BATCHES[-1]
                or tuple(x.shape[1:]) != (3, self.image_size, self.image_size)
                or x.device != self.device or x.dtype != self.torch.float32):
            raise ValueError('Expected FP32 CUDA crops, actual batch size 1 through 6')
        x = x.contiguous()
        if not self.context.set_input_shape('rgb', tuple(x.shape)):
            raise RuntimeError('TensorRT batch shape rejected')
        if not self.context.set_tensor_address('rgb', x.data_ptr()):
            raise RuntimeError('TensorRT input binding rejected')
        outs = []
        for name in OUTPUTS:
            shape = tuple(self.context.get_tensor_shape(name))
            if shape != (x.shape[0], 1024, self.image_size // 16, self.image_size // 16):
                raise RuntimeError('Unexpected RADIO feature dimensions: ' + str(shape))
            out = self.torch.empty(shape, dtype=self.torch.float32, device=self.device)
            if not self.context.set_tensor_address(name, out.data_ptr()):
                raise RuntimeError('TensorRT output binding rejected')
            outs.append(out)
        if not self.context.execute_async_v3(self.torch.cuda.current_stream(self.device).cuda_stream):
            raise RuntimeError('TensorRT batch execution failed')
        self.bindings = (x, outs)
        self.calls += 1
        key = str(tuple(x.shape))
        self.input_shapes[key] = self.input_shapes.get(key, 0) + 1
        return outs if intermediates_only else (None, outs)


@contextmanager
def batch_radio_context(radio, engine_path, device, image_size, torch, factory=BatchRadioRunner):
    torch.cuda.synchronize(device)
    runner = None
    try:
        radio.to('cpu')
        torch.cuda.empty_cache()
        runner = factory(engine_path, device, image_size)
        with replace_method(radio, 'forward_intermediates', runner.forward_intermediates):
            yield runner
    finally:
        torch.cuda.synchronize(device)
        if runner is not None:
            # The caller may retain the audit object after the with statement.
            runner.bindings = None
            runner.context = runner.engine = runner.runtime = None
        torch.cuda.empty_cache()
        radio.to(device)
        torch.cuda.synchronize(device)
