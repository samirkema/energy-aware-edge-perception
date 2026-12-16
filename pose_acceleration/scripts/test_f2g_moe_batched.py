"""Numerical tests using real PyTorch; run in the existing F2G environment.

CPU cases always run. CUDA cases run too when PyTorch can access a GPU.
No F2G checkout or model checkpoint is needed for these small tests.
"""
import unittest

import torch

from f2g_moe_batched import BatchedExperts, BatchedMoeContext


class Expert(torch.nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.fc1 = torch.nn.Linear(width, hidden)
        self.act = torch.nn.GELU()
        self.fc2 = torch.nn.Linear(hidden, width)
        self.drop = torch.nn.Dropout(.2)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class ReferenceMoe(torch.nn.Module):
    """Independent explicit-token reference; tests the routing/index mapping."""
    def __init__(self, experts=4, top_k=2, width=7, hidden=11):
        super().__init__()
        self.num_experts, self.top_k = experts, top_k
        self.experts = torch.nn.ModuleList([Expert(width, hidden) for _ in range(experts)])
        self.gate = torch.nn.Linear(width, experts)

    def forward(self, x):
        probs = self.gate(x).softmax(-1)
        weights, indices = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        result = torch.zeros_like(x)
        for batch in range(x.shape[0]):
            for token in range(x.shape[1]):
                for choice in range(self.top_k):
                    expert = int(indices[batch, token, choice])
                    result[batch, token] += weights[batch, token, choice] * self.experts[expert](x[batch, token])
        return result


class BatchedMoeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    def test_matches_token_reference_across_routing_shapes_and_layouts(self):
        for device in self.devices:
            for dtype in (torch.float32, torch.float64):
                for top_k in (1, 2, 4):
                    for layout in ("contiguous", "strided"):
                        with self.subTest(device=device, dtype=dtype, top_k=top_k, layout=layout):
                            module = ReferenceMoe(top_k=top_k).to(device=device, dtype=dtype).eval()
                            x = torch.randn(2, 5, 7 if layout == "contiguous" else 14, device=device, dtype=dtype)
                            if layout == "strided":
                                x = x[..., ::2]
                            with torch.inference_mode():
                                torch.testing.assert_close(BatchedExperts(module)(x), module(x), rtol=1e-4, atol=1e-6)

    def test_inactive_experts_and_equal_gate_scores(self):
        for device in self.devices:
            for tied in (False, True):
                with self.subTest(device=device, tied=tied), torch.inference_mode():
                    module = ReferenceMoe().to(device).eval()
                    module.gate.weight.zero_()
                    module.gate.bias.copy_(torch.tensor([0., 0., 0., 0.] if tied else [30., 20., -20., -30.], device=device))
                    x = torch.randn(1, 1, 7, device=device)
                    torch.testing.assert_close(BatchedExperts(module)(x), module(x), rtol=1e-4, atol=1e-6)

    def test_state_dict_and_forward_are_restored_after_exception(self):
        module = ReferenceMoe().eval()
        state = {name: value.clone() for name, value in module.state_dict().items()}
        with torch.inference_mode():
            x = torch.randn(1, 3, 7)
            reference = module(x)
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with BatchedMoeContext([("layer", module)]) as packed:
                    self.assertGreater(packed.packed_bytes, 0)
                    torch.testing.assert_close(module(x), reference, rtol=1e-4, atol=1e-6)
                    raise RuntimeError("intentional")
            self.assertNotIn("forward", vars(module))
            torch.testing.assert_close(module(x), reference, rtol=0, atol=0)
        for name, value in module.state_dict().items():
            torch.testing.assert_close(value, state[name], rtol=0, atol=0)

    def test_existing_instance_override_restored(self):
        module = ReferenceMoe().eval()
        override = lambda x: x + 1
        module.forward = override
        with BatchedMoeContext([("layer", module)]):
            self.assertIsNot(module.forward, override)
        self.assertIs(module.forward, override)

    def test_training_grad_and_unsupported_activation_are_rejected(self):
        module = ReferenceMoe()
        with self.assertRaisesRegex(ValueError, "eval"):
            BatchedExperts(module)
        module.eval()
        packed = BatchedExperts(module)
        with self.assertRaisesRegex(RuntimeError, "inference-only"):
            packed(torch.randn(1, 2, 7))
        # A replacement module starts in training mode; isolate the activation check.
        module.experts[0].act = torch.nn.ReLU().eval()
        with self.assertRaisesRegex(TypeError, "GELU"):
            BatchedExperts(module)


if __name__ == "__main__":
    print("PyTorch", torch.__version__, "CUDA available:", torch.cuda.is_available(), flush=True)
    unittest.main(verbosity=2)
