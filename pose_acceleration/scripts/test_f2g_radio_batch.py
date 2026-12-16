"""CPU boundary tests; these do not validate actual TensorRT GPU execution."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import f2g_radio_batch as batch
from profile_f2g_original import digest


class BatchBuilderTests(unittest.TestCase):
    def fake_trt(self, *, index=0, valid=True, serialized=b'engine'):
        profile = MagicMock()
        profile.__bool__.return_value = valid
        profile.set_shape.return_value = None
        profile.get_shape.return_value = batch.profile_shapes(336)
        config = MagicMock()
        config.add_optimization_profile.return_value = index
        network = MagicMock(num_inputs=1)
        network.get_input.return_value = SimpleNamespace(name='rgb', shape=(-1, 3, 336, 336))
        builder = MagicMock()
        builder.create_network.return_value = network
        builder.create_builder_config.return_value = config
        builder.create_optimization_profile.return_value = profile
        builder.build_serialized_network.return_value = serialized
        trt = SimpleNamespace(Logger=MagicMock(WARNING='warning'), Builder=MagicMock(return_value=builder),
                              OnnxParser=MagicMock(return_value=MagicMock(parse_from_file=lambda _: True)),
                              MemoryPoolType=SimpleNamespace(WORKSPACE='workspace'),
                              BuilderFlag=SimpleNamespace(TF32='tf32', FP16='fp16'))
        return trt, builder, config, profile, network

    def test_none_setter_and_zero_profile_index_build_fp32(self):
        trt, builder, config, profile, _ = self.fake_trt()
        with tempfile.TemporaryDirectory() as temp:
            engine = Path(temp) / 'radio.engine'
            batch.build_batch_engine(Path(temp) / 'radio.onnx', engine, 336, trt)
            self.assertEqual(engine.read_bytes(), b'engine')
            self.assertFalse(engine.with_suffix('.tmp.engine').exists())
        profile.set_shape.assert_called_once_with('rgb', *batch.profile_shapes(336))
        self.assertEqual({c.args[0] for c in config.clear_flag.call_args_list}, {'tf32', 'fp16'})
        config.set_memory_pool_limit.assert_called_once_with('workspace', 2 * 2**30)
        builder.build_serialized_network.assert_called_once()

    def test_invalid_profile_and_static_onnx_stop_before_build(self):
        for setting in ('negative', 'invalid', 'static'):
            trt, builder, _, _, network = self.fake_trt(index=-1 if setting == 'negative' else 0,
                                                        valid=setting != 'invalid')
            if setting == 'static':
                network.get_input.return_value.shape = (1, 3, 336, 336)
            with tempfile.TemporaryDirectory() as temp, self.assertRaises((ValueError, RuntimeError)):
                batch.build_batch_engine(Path(temp) / 'radio.onnx', Path(temp) / 'radio.engine', 336, trt)
            builder.build_serialized_network.assert_not_called()

    def test_failed_serialization_does_not_publish_engine(self):
        trt, *_ = self.fake_trt(serialized=None)
        with tempfile.TemporaryDirectory() as temp:
            engine = Path(temp) / 'radio.engine'
            with self.assertRaisesRegex(RuntimeError, 'build failed'):
                batch.build_batch_engine(Path(temp) / 'radio.onnx', engine, 336, trt)
            self.assertFalse(engine.exists())

    def test_cache_rejects_changed_engine_export_and_precision(self):
        base = dict(mode='fp32', tf32=False, batch=1, image_size=336)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'weights/radio-integration-cache' / batch.cache_key(base)
            source.mkdir(parents=True)
            (source / 'radio.onnx').write_bytes(b'onnx')
            (source / 'weights.bin').write_bytes(b'weights')
            identity = batch.batch_identity(base, batch.export_hashes(source))
            cache = root / 'weights/radio-batch-cache' / batch.cache_key(identity)
            cache.mkdir(parents=True)
            (cache / 'identity.json').write_text(json.dumps(identity))
            engine = cache / 'radio.engine'
            engine.write_bytes(b'engine')
            expected = digest(engine)
            (cache / 'engine.json').write_text(json.dumps(dict(engine_sha256=expected)))
            report = dict(status='ENGINE_READY_CHECKS_PENDING', source_cache=str(source), cache=str(cache),
                          identity=identity, engine_sha256=expected)
            report_path = root / 'build_status.json'
            report_path.write_text(json.dumps(report))
            self.assertEqual(batch.checked_batch_build(report_path, root, base)[0], engine.resolve())
            engine.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'engine missing/changed'):
                batch.checked_batch_build(report_path, root, base)
            engine.write_bytes(b'engine')
            (source / 'weights.bin').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'identity/source changed'):
                batch.checked_batch_build(report_path, root, base)
        with self.assertRaisesRegex(ValueError, 'FP32'):
            batch.batch_identity({**base, 'mode': 'fp16'}, {})


class Tensor:
    def __init__(self, shape, device='cuda:0', dtype='fp32'):
        self.shape, self.device, self.dtype = shape, device, dtype
        self.ndim = len(shape)
    def contiguous(self): return self
    def data_ptr(self): return id(self)


class BatchRuntimeTests(unittest.TestCase):
    def runner(self):
        runner = batch.BatchRadioRunner.__new__(batch.BatchRadioRunner)
        runner.device, runner.image_size = 'cuda:0', 336
        runner.torch = SimpleNamespace(float32='fp32', empty=lambda shape, **kw: Tensor(shape, **kw),
                                       cuda=SimpleNamespace(current_stream=lambda _: SimpleNamespace(cuda_stream=7)))
        runner.context = MagicMock()
        runner.context.set_input_shape.side_effect = lambda _, shape: setattr(runner, 'shape', shape) or True
        runner.context.get_tensor_shape.side_effect = lambda _: (runner.shape[0], 1024, 21, 21)
        runner.context.set_tensor_address.return_value = True
        runner.context.execute_async_v3.return_value = True
        runner.calls, runner.input_shapes = 0, {}
        return runner

    def test_runtime_binds_all_outputs_and_keeps_batch_dimension(self):
        runner = self.runner()
        for n in (1, 2, 4, 6):
            out = runner.forward_intermediates(Tensor((n, 3, 336, 336)), indices=[8, 16, 23], intermediates_only=True)
            self.assertEqual([v.shape for v in out], [(n, 1024, 21, 21)] * 3)
        self.assertEqual(runner.calls, 4)
        self.assertEqual(len(runner.input_shapes), 4)
        runner.context.execute_async_v3.assert_called_with(7)

    def test_invalid_shape_dtype_device_and_binding_stop_execution(self):
        for x in (Tensor((7, 3, 336, 336)), Tensor((0, 3, 336, 336)), Tensor((2, 3, 224, 224)),
                  Tensor((2, 3, 336, 336), dtype='fp16'), Tensor((2, 3, 336, 336), device='cpu')):
            runner = self.runner()
            with self.assertRaises(ValueError): runner.forward_intermediates(x)
            runner.context.execute_async_v3.assert_not_called()
        runner = self.runner()
        runner.context.set_tensor_address.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'binding rejected'):
            runner.forward_intermediates(Tensor((2, 3, 336, 336)))
        runner.context.execute_async_v3.assert_not_called()

    def test_context_restores_method_device_and_drops_engine_after_failure(self):
        class Radio:
            def __init__(self): self.device = 'cuda:0'
            def to(self, device): self.device = device
            def forward_intermediates(self, x): return x
        for construction_failure in (False, True):
            radio = Radio()
            torch = SimpleNamespace(cuda=MagicMock())
            runner = SimpleNamespace(forward_intermediates=lambda x: 'trt', bindings=object(),
                                     context=object(), engine=object(), runtime=object())
            def factory(*args):
                if construction_failure: raise RuntimeError('construction')
                return runner
            with self.assertRaises(RuntimeError):
                with batch.batch_radio_context(radio, 'engine', 'cuda:0', 336, torch, factory=factory):
                    self.assertEqual(radio.forward_intermediates(1), 'trt')
                    raise RuntimeError('body')
            self.assertEqual(radio.device, 'cuda:0')
            self.assertNotIn('forward_intermediates', vars(radio))
            self.assertEqual(radio.forward_intermediates(1), 1)
            if not construction_failure:
                self.assertIsNone(runner.context)
                self.assertIsNone(runner.bindings)


if __name__ == '__main__':
    unittest.main(verbosity=2)
