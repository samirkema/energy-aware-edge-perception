"""CPU checks for profiler accounting/restoration; these do not validate CUDA."""
import unittest
from types import SimpleNamespace

from profile_f2g_original import COMPONENTS, ComponentRanges, Ranges, clock_agreement, component_values, stage_values


def fake_torch():
    clock = [0]

    class Event:
        def __init__(self, enable_timing):
            self.timestamp = None

        def record(self):
            clock[0] += 1
            self.timestamp = clock[0]

        def elapsed_time(self, other):
            return float(other.timestamp - self.timestamp)

    return SimpleNamespace(cuda=SimpleNamespace(Event=Event, current_stream=lambda: "stream0"))


class ProfilerAccountingTests(unittest.TestCase):
    def test_missing_transfer_is_an_error_not_a_zero_measurement(self):
        with self.assertRaisesRegex(RuntimeError, "upload"):
            stage_values(dict(model=100))

    def test_invalid_cuda_timings_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Invalid"):
            stage_values(dict(model=0, upload=1))
        with self.assertRaisesRegex(RuntimeError, "Invalid"):
            stage_values(dict(model=10, upload=-1))

    def test_wrappers_preserve_result_restore_methods_and_reset(self):
        class Toy:
            def forward(self, x):
                return x + 3

        item = Toy()
        method = Toy.forward
        with Ranges(fake_torch()) as ranges:
            ranges.wrap(item, "forward", "model")
            for _ in range(2):
                ranges.begin()
                self.assertEqual(item.forward(4), 7)
                self.assertTrue(ranges.slots[0][3])
                self.assertEqual(ranges.slots[0][1].elapsed_time(ranges.slots[0][2]), 1)
        self.assertNotIn("forward", vars(item))
        self.assertIs(item.forward.__func__, method)

    def test_class_method_and_instance_override_restored_after_failure(self):
        class Observation:
            def tensors(self, device):
                return device

        item = SimpleNamespace(decode=lambda value: value * 2)
        original_decode, original_tensors = item.decode, Observation.tensors
        with self.assertRaisesRegex(ValueError, "simulated failure"):
            with Ranges(fake_torch()) as ranges:
                ranges.wrap(Observation, "tensors", "upload")
                ranges.wrap(item, "decode", "decode", gpu=False)
                ranges.begin()
                self.assertEqual(Observation().tensors("cuda"), "cuda")
                self.assertEqual(item.decode(2), 4)
                raise ValueError("simulated failure")
        self.assertIs(Observation.tensors, original_tensors)
        self.assertIs(item.decode, original_decode)

    def test_clock_disagreement_is_reported(self):
        self.assertEqual(clock_agreement(30, 27.5)["status"], "REVIEW")
        self.assertEqual(clock_agreement(30, 30)["status"], "OK")
        self.assertEqual(clock_agreement(30, 0)["status"], "REVIEW")


class ComponentAccountingTests(unittest.TestCase):
    def spans(self):
        return dict(model=(0, 100), base_model=(1, 94), radio=(3, 53),
                    dgcnn=(58, 68), transformer_inclusive=(70, 90),
                    moe_a=(72, 76), moe_b=(80, 85))

    def test_nested_moe_is_not_counted_twice_and_functional_lifting_is_included(self):
        result = component_values(self.spans(), ["moe_a", "moe_b"])
        self.assertEqual(result["feature_lifting"], 5)
        self.assertEqual(result["transformer_inclusive"], 20)
        self.assertEqual(result["transformer_excl_moe"], 11)
        self.assertEqual(result["moe"], 9)
        self.assertEqual(result["decoders"], 6)
        self.assertEqual(result["decoder_preparation"], 4)
        self.assertEqual(result["other_model"], 9)
        self.assertEqual(sum(result[name] for name in COMPONENTS), 100)

    def test_checkpoint_without_moe_reports_zero_only_when_no_modules_expected(self):
        result = component_values(self.spans(), [])
        self.assertEqual(result["moe"], 0)
        self.assertEqual(result["transformer_excl_moe"], 20)
        with self.assertRaisesRegex(RuntimeError, "Missing component"):
            component_values(self.spans(), ["moe_missing"])

    def test_overlapping_moe_or_wrong_stage_order_is_rejected(self):
        for update in ({"moe_b": (75, 85)}, {"moe_b": (89, 92)},
                       {"radio": (3, 60)}, {"base_model": (1, 89)}):
            with self.subTest(update=update):
                with self.assertRaisesRegex(RuntimeError, "order/containment"):
                    component_values(self.spans() | update, ["moe_a", "moe_b"])

    def test_nonfinite_intervals_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Invalid component"):
            component_values(self.spans() | {"radio": (3, float("nan"))}, [])

    def test_component_wrappers_partition_calls_and_restore_on_exit(self):
        class Toy:
            def upload(self, x): return x
            def radio(self, x): return x + 1
            def dgcnn(self, x): return x * 2
            def moe(self, x): return x + 3
            def transformer(self, x): return self.moe(x)
            def base(self, x): return self.transformer(self.dgcnn(self.radio(x)))
            def model(self, x): return self.base(x) + 4

        item = Toy()
        with ComponentRanges(fake_torch()) as ranges:
            for method, label in (("upload", "upload"), ("model", "model"), ("base", "base_model"),
                                  ("radio", "radio"), ("dgcnn", "dgcnn"),
                                  ("transformer", "transformer_inclusive"), ("moe", "moe_a")):
                ranges.wrap(item, method, label)
            ranges.moe_labels = ["moe_a"]
            for _ in range(2):
                ranges.begin()
                self.assertEqual(item.model(item.upload(2)), 13)
                result = ranges.collect()
                self.assertEqual(sum(result[key] for key in COMPONENTS), result["model"])
                self.assertEqual(result["transformer_excl_moe"] + result["moe"], result["transformer_inclusive"])
        self.assertEqual(vars(item), {})
        self.assertEqual(item.model(2), 13)

    def test_changed_stream_is_rejected_and_wrappers_restored(self):
        fake = fake_torch()
        item = SimpleNamespace(forward=lambda: 7)
        original = item.forward
        with self.assertRaisesRegex(RuntimeError, "single-stream"):
            with ComponentRanges(fake) as ranges:
                ranges.wrap(item, "forward", "model")
                fake.cuda.current_stream = lambda: "stream1"
                item.forward()
        self.assertIs(item.forward, original)


if __name__ == "__main__":
    unittest.main()
