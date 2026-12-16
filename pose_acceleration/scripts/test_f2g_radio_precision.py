from pathlib import Path
from types import SimpleNamespace
import unittest

from f2g_radio_precision import (MODES, MARGIN_PP, precision_identity, cache_key, keep_fp32,
                                 configure_precision, decide)

HERE = Path(__file__).parent
BASE = dict(mode='fp32', tf32=False, batch=1, image_size=336)


class FakeTrt:
    class LayerType:
        NORMALIZATION, SOFTMAX, REDUCE, ELEMENTWISE, UNARY, MATRIX_MULTIPLY = range(6)

    class ElementWiseOperation:
        SUM, POW, DIV = range(3)

    class UnaryOperation:
        EXP, SQRT = range(2)

    class BuilderFlag:
        TF32, FP16, OBEY_PRECISION_CONSTRAINTS = 'TF32', 'FP16', 'OBEY'

    float32, float16, int32 = 'float32', 'float16', 'int32'


class FakeLayer:
    def __init__(self, kind, op=None, dtype='float32'):
        self.type, self.op, self.num_outputs, self.precision, self.outputs = kind, op, 1, None, {}
        self.dtype = dtype

    def get_output(self, i):
        return SimpleNamespace(dtype=self.dtype)

    def set_output_type(self, i, t):
        self.outputs[i] = t


class FakeConfig:
    def __init__(self):
        self.flags = {'TF32'}  # TensorRT enables TF32 by default

    def set_flag(self, f):
        self.flags.add(f)

    def clear_flag(self, f):
        self.flags.discard(f)


class PrecisionTests(unittest.TestCase):
    def test_identity_is_mode_specific_and_requires_fp32_source(self):
        keys = {cache_key(precision_identity(BASE, {'radio.onnx': 'x'}, m, HERE)) for m in MODES}
        self.assertEqual(len(keys), 3)
        with self.assertRaises(ValueError):
            precision_identity(BASE, {}, 'int8', HERE)
        with self.assertRaises(ValueError):
            precision_identity(dict(BASE, mode='fp16'), {}, 'tf32', HERE)

    def test_mixed_pins_only_sensitive_layers(self):
        T = FakeTrt
        sensitive = [FakeLayer(T.LayerType.NORMALIZATION), FakeLayer(T.LayerType.SOFTMAX), FakeLayer(T.LayerType.REDUCE),
                     FakeLayer(T.LayerType.ELEMENTWISE, T.ElementWiseOperation.POW),
                     FakeLayer(T.LayerType.ELEMENTWISE, T.ElementWiseOperation.DIV),
                     FakeLayer(T.LayerType.UNARY, T.UnaryOperation.SQRT)]
        other = [FakeLayer(T.LayerType.MATRIX_MULTIPLY), FakeLayer(T.LayerType.ELEMENTWISE, T.ElementWiseOperation.SUM),
                 FakeLayer(T.LayerType.UNARY, T.UnaryOperation.EXP),
                 FakeLayer(T.LayerType.ELEMENTWISE, T.ElementWiseOperation.DIV, dtype='int32'),  # shape arithmetic
                 FakeLayer(T.LayerType.REDUCE, dtype='int32')]
        self.assertTrue(all(keep_fp32(l, T) for l in sensitive))
        self.assertFalse(any(keep_fp32(l, T) for l in other))
        layers = sensitive + other
        network = SimpleNamespace(num_layers=len(layers), get_layer=lambda i: layers[i])
        config = FakeConfig()
        self.assertEqual(configure_precision(config, network, 'mixed', T), len(sensitive))
        self.assertEqual(config.flags, {'FP16', 'OBEY'})
        self.assertTrue(all(l.precision == 'float32' and l.outputs == {0: 'float32'} for l in sensitive))
        self.assertTrue(all(l.precision is None for l in other))

    def test_flags_per_mode(self):
        network = SimpleNamespace(num_layers=0, get_layer=None)
        for mode, flags in (('tf32', {'TF32'}), ('fp16', {'FP16'})):
            config = FakeConfig()
            self.assertEqual(configure_precision(config, network, mode, FakeTrt), 0)
            self.assertEqual(config.flags, flags)

    def test_decision_rule(self):
        self.assertEqual(MARGIN_PP, 0.2)
        self.assertEqual(decide(28.6857, 28.6857 - 0.2, 186, 0)['decision'], 'ACCEPT')
        self.assertEqual(decide(28.6857, 28.6857 - 0.2001, 186, 0)['decision'], 'REJECT')
        self.assertEqual(decide(28.6857, 29.0, 186, 0)['decision'], 'ACCEPT')
        self.assertEqual(decide(28.6857, 28.6857, 185, 1)['decision'], 'REJECT')


if __name__ == '__main__':
    unittest.main(verbosity=2)
