"""CPU tests: sparse top-k dispatch equals the dense batched MoE and the original expert loop."""
import unittest

import torch
from torch import nn

from f2g_moe_batched import BatchedExperts, BatchedMoeContext
from f2g_moe_sparse import SparseExperts, SparseMoeContext


class Mlp(nn.Module):  # same structure as upstream f2g_pose.transformer.Mlp
    def __init__(self, d, h):
        super().__init__()
        self.fc1, self.act, self.fc2, self.drop = nn.Linear(d, h), nn.GELU(), nn.Linear(h, d), nn.Dropout(0.0)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class MoeMlp(nn.Module):  # upstream forward, inference path
    def __init__(self, d=32, h=64, experts=8, top_k=2):
        super().__init__()
        self.num_experts, self.top_k = experts, top_k
        self.experts = nn.ModuleList([Mlp(d, h) for _ in range(experts)])
        self.gate = nn.Linear(d, experts)

    def forward(self, x):
        w = torch.softmax(self.gate(x), dim=-1)
        tw, ti = torch.topk(w, self.top_k, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x)
        for i in range(self.num_experts):
            mask = ti == i
            if not mask.any():
                continue
            out += self.experts[i](x) * (mask.float() * tw).sum(dim=-1).unsqueeze(-1)
        return out


def make(seed=0, **kw):
    torch.manual_seed(seed)
    return MoeMlp(**kw).eval()


class SparseMoeTests(unittest.TestCase):
    def check(self, module, x):
        with torch.inference_mode():
            reference = module(x)
            dense = BatchedExperts(module)(x)
            sparse = SparseExperts(module)(x)
        torch.testing.assert_close(sparse, dense, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(sparse, reference, rtol=1e-5, atol=1e-6)

    def test_matches_dense_and_original(self):
        module = make()
        for batch, tokens in ((1, 128), (5, 128), (6, 7)):
            self.check(module, torch.randn(batch, tokens, 32))

    def test_expert_with_zero_tokens(self):
        module = make(1)
        with torch.no_grad():
            module.gate.weight.zero_()
            module.gate.bias.copy_(torch.tensor([5.0, 4.0, 0, 0, 0, 0, 0, -9.0]))  # route all to experts 0,1
        x = torch.randn(2, 16, 32)
        with torch.inference_mode():
            _, ti = SparseExperts(module).route(x)
        self.assertEqual(set(ti.unique().tolist()), {0, 1})
        self.check(module, x)

    def test_top_k_one_and_four(self):
        for k in (1, 4):
            self.check(make(2, top_k=k), torch.randn(3, 20, 32))

    def test_context_patches_and_restores(self):
        modules = [('a', make(3)), ('b', make(4))]
        x = torch.randn(2, 9, 32)
        with torch.inference_mode():
            before = [m(x) for _, m in modules]
            with SparseMoeContext(modules) as ctx:
                self.assertTrue(all(isinstance(vars(m)['forward'], SparseExperts) for _, m in modules))
                inside = [m(x) for _, m in modules]
                self.assertGreater(ctx.packed_bytes, 0)
            self.assertTrue(all('forward' not in vars(m) for _, m in modules))
        for a, b in zip(before, inside):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

    def test_rejects_grad(self):
        # The CUDA-autocast guard (same as BatchedExperts) cannot be exercised on CPU.
        module, x = make(5), torch.randn(1, 4, 32)
        with self.assertRaises(RuntimeError):
            SparseExperts(module)(x)  # grad enabled


if __name__ == '__main__':
    unittest.main(verbosity=2)
