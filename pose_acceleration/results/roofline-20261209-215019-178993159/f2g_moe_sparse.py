"""Sparse top-k expert execution for F2G's MoeMlp (inference only, FP32).

The dense batched version (f2g_moe_batched.BatchedExperts) runs every expert on
every token and then keeps the top-2 outputs. Here each token is dispatched only
to its routed experts: assignments are sorted by expert, each expert runs one
GEMM pair on its contiguous slice, and outputs are scattered back and combined
with the same routing weights in the same top-k order.

Gate, softmax, top-k and renormalization are identical to BatchedExperts. Slice
sizes need the per-expert counts on the host: one GPU->CPU sync per MoE block
(the original module needed one per expert per block; the dense batched one none).
Weight packing and validation are inherited from BatchedExperts (no extra copies
beyond its packed weights). New file: f2g_moe_batched.py stays unchanged.
"""
from __future__ import annotations

from f2g_moe_batched import _ABSENT, BatchedExperts, BatchedMoeContext


class SparseExperts(BatchedExperts):
    def route(self, x):
        torch = self.torch
        gate_weights = torch.softmax(self.module.gate(x), dim=-1)
        top_weights, top_indices = torch.topk(gate_weights, self.top_k, dim=-1)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        return top_weights, top_indices

    def __call__(self, x):
        torch = self.torch
        if self.module.training or torch.is_grad_enabled():
            raise RuntimeError("Sparse MoE is inference-only: use eval() and inference_mode()/no_grad()")
        if torch.is_autocast_enabled():
            raise RuntimeError("Keep autocast disabled for this FP32 comparison")
        if x.ndim != 3 or x.shape[-1] != self.w1.shape[1] or x.dtype != self.w1.dtype or x.device != self.w1.device:
            raise ValueError("Unexpected MoE input shape, device or dtype")
        batch, tokens, width = x.shape
        k = self.top_k
        top_weights, top_indices = self.route(x)
        flat = x.reshape(batch * tokens, width)
        assignments = top_indices.reshape(-1)  # assignment a = token * k + j
        order = torch.argsort(assignments, stable=True)
        counts = torch.bincount(assignments, minlength=self.expert_count).tolist()  # the one host sync
        routed = flat.index_select(0, order // k)
        result = torch.empty((assignments.numel(), width), dtype=x.dtype, device=x.device)
        start = 0
        for expert, count in enumerate(counts):
            if count:
                rows = routed[start:start + count]
                hidden = torch.nn.functional.gelu(rows @ self.w1[expert] + self.b1[expert],
                                                  approximate=self.approximate)
                result[start:start + count] = hidden @ self.w2[expert] + self.b2[expert]
            start += count
        per_assignment = torch.empty_like(result)
        per_assignment[order] = result
        mixed = (per_assignment.reshape(-1, k, width) * top_weights.reshape(-1, k, 1)).sum(dim=1)
        return mixed.reshape(batch, tokens, width)


class SparseMoeContext(BatchedMoeContext):
    """Same patching as BatchedMoeContext, with SparseExperts adapters."""
    def __enter__(self):
        if not self.named_modules:
            raise ValueError("No MoE modules found")
        if self.patches:
            raise RuntimeError("Context is already active")
        try:
            self.adapters = {name: SparseExperts(module) for name, module in self.named_modules}
            self.packed_bytes = sum(adapter.packed_bytes for adapter in self.adapters.values())
            for name, module in self.named_modules:
                previous = vars(module).get("forward", _ABSENT)
                self.patches.append((module, previous))
                module.forward = self.adapters[name]
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

