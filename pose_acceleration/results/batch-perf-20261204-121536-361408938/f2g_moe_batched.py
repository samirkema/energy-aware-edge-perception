"""Inference-only batched expert execution for F2G's existing MoeMlp weights.

Two batched GEMMs replace the Python expert loop and its tensor-to-bool checks.
This remains dense expert computation, not sparse token dispatch. Weight packing
is outside inference timing and consumes additional memory. Rebuild the adapter
after any weight change; use only inside eval + torch.inference_mode/no_grad.
"""
from __future__ import annotations

_ABSENT = object()


class BatchedExperts:
    def __init__(self, module):
        import torch
        self.torch = torch
        if module.training or any(child.training for child in module.modules()):
            raise ValueError("Batched MoE requires all modules in eval mode")
        experts = list(module.experts)
        if not experts or len(experts) != module.num_experts or not 1 <= module.top_k <= len(experts):
            raise ValueError("Invalid expert count/top-k")
        if type(module.gate) is not torch.nn.Linear:
            raise TypeError("Expected the original linear gate")
        first = experts[0]
        for expert in experts:
            if (type(expert.fc1) is not torch.nn.Linear or type(expert.fc2) is not torch.nn.Linear
                    or type(expert.act) is not torch.nn.GELU or type(expert.drop) is not torch.nn.Dropout):
                raise TypeError("Expected the original Linear/GELU/Dropout/Linear expert")
            if expert.act.approximate != first.act.approximate:
                raise ValueError("All experts must use the same GELU approximation")
            if expert.fc1.weight.shape != first.fc1.weight.shape or expert.fc2.weight.shape != first.fc2.weight.shape:
                raise ValueError("All experts must have matching dimensions")
            if expert.fc1.bias is None or expert.fc2.bias is None:
                raise ValueError("Expected original F2G expert biases")
        if first.fc2.in_features != first.fc1.out_features or first.fc2.out_features != first.fc1.in_features:
            raise ValueError("Expert output must match its input dimension")
        if module.gate.in_features != first.fc1.in_features or module.gate.out_features != len(experts):
            raise ValueError("Gate dimensions do not match the experts")
        weights = [p for expert in experts for p in expert.parameters()] + list(module.gate.parameters())
        if any(p.device != weights[0].device or p.dtype != weights[0].dtype for p in weights):
            raise ValueError("Mixed expert/gate devices or dtypes are unsupported")
        if weights[0].dtype not in (torch.float32, torch.float64):
            raise ValueError("This first optimization is validated for FP32/FP64 only")
        self.module = module
        self.expert_count = len(experts)
        self.top_k = module.top_k
        self.approximate = first.act.approximate
        with torch.no_grad():
            # Store transposed contiguous matrices once, not inside forward.
            self.w1 = torch.stack([e.fc1.weight.detach().T for e in experts]).contiguous()
            self.b1 = torch.stack([e.fc1.bias.detach() for e in experts]).unsqueeze(1)
            self.w2 = torch.stack([e.fc2.weight.detach().T for e in experts]).contiguous()
            self.b2 = torch.stack([e.fc2.bias.detach() for e in experts]).unsqueeze(1)
        self.packed_bytes = sum(p.numel() * p.element_size() for p in (self.w1, self.b1, self.w2, self.b2))

    def __call__(self, x):
        torch = self.torch
        if self.module.training or torch.is_grad_enabled():
            raise RuntimeError("Batched MoE is inference-only: use eval() and inference_mode()/no_grad()")
        if torch.is_autocast_enabled():
            raise RuntimeError("Keep autocast disabled for this FP32 comparison")
        if x.ndim != 3 or x.shape[-1] != self.w1.shape[1] or x.dtype != self.w1.dtype or x.device != self.w1.device:
            raise ValueError("Unexpected MoE input shape, device or dtype")
        batch, tokens, width = x.shape
        # Identical gate, softmax, top-k and normalization to the original.
        gate_weights = torch.softmax(self.module.gate(x), dim=-1)
        top_weights, top_indices = torch.topk(gate_weights, self.top_k, dim=-1)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        flat = x.reshape(batch * tokens, width)
        hidden = torch.bmm(flat.unsqueeze(0).expand(self.expert_count, -1, -1), self.w1)
        hidden = torch.nn.functional.gelu(hidden + self.b1, approximate=self.approximate)
        output = torch.bmm(hidden, self.w2) + self.b2
        # Gather only selected expert outputs for each token, then combine.
        selected = output.permute(1, 0, 2).gather(
            1, top_indices.reshape(-1, self.top_k, 1).expand(-1, -1, width))
        mixed = (selected * top_weights.reshape(-1, self.top_k, 1)).sum(dim=1)
        return mixed.reshape(batch, tokens, width)


class BatchedMoeContext:
    """Temporarily replace selected forwards; checkpoint/state_dict is untouched."""
    def __init__(self, named_modules):
        self.named_modules = list(named_modules)
        self.adapters = {}
        self.patches = []
        self.packed_bytes = 0

    def __enter__(self):
        if not self.named_modules:
            raise ValueError("No MoE modules found")
        if self.patches:
            raise RuntimeError("Context is already active")
        try:
            self.adapters = {name: BatchedExperts(module) for name, module in self.named_modules}
            self.packed_bytes = sum(adapter.packed_bytes for adapter in self.adapters.values())
            for name, module in self.named_modules:
                previous = vars(module).get("forward", _ABSENT)
                self.patches.append((module, previous))
                module.forward = self.adapters[name]
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for module, previous in reversed(self.patches):
            if previous is _ABSENT:
                delattr(module, "forward")
            else:
                module.forward = previous
        self.patches.clear()
        self.adapters.clear()
