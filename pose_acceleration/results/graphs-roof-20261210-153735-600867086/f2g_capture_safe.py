"""Capture-safe replacement for F2G's index_points (inference adapter; upstream files unchanged).

Upstream transformer.index_points builds its batch index on the CPU and copies it to the GPU
(torch.arange(B).to(device)) on every call: a pageable host-to-device copy, which CUDA Graph capture
forbids. Creating it on the device gives the same integer indices, so outputs are bit-identical.
"""
from contextlib import contextmanager


def index_points_on_device(points, idx):
    import torch
    batch = points.shape[0]
    view_shape = [batch] + [1] * (idx.dim() - 1)
    batch_indices = torch.arange(batch, dtype=torch.long, device=points.device).view(view_shape).expand_as(idx)
    return points[batch_indices, idx, :]


@contextmanager
def capture_safe_index_points():
    import f2g_pose.transformer as transformer
    original = transformer.index_points
    transformer.index_points = index_points_on_device
    try:
        yield original
    finally:
        transformer.index_points = original
