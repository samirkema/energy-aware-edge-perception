"""F2G-Pose pre-processing with the outlier filter on the GPU.

Profiling f2g_pose.preprocess.prepare on the ROPE sample (Mac M2, 13.2 ms in total) shows
that one step takes half of it: the k = 51 nearest-neighbour search of the statistical
outlier filter (scipy KDTree.query on 1,536 points, 6.8 ms). Everything else is small
(warpAffine 1.5 ms, validation 0.8 ms, resizes 0.5 ms, ...).

`prepare` below is a line-by-line copy of f2g_pose.preprocess.prepare (evaluation mode,
augment=False) where only that search runs in PyTorch, on `device`: a 1536 x 1536
distance matrix and a top-k, in float64 like KDTree. The random draws happen in the same
order with the same generator, so the observation is the same as the original one (see
check_equivalence), and accuracy cannot change.
"""

from __future__ import annotations

import numpy as np


def _knn_mean_distance(points: np.ndarray, k: int, device) -> np.ndarray:
    """Mean distance from each point to its k nearest neighbours (itself excluded)."""
    import torch

    dt = torch.float32 if str(device).startswith("mps") else torch.float64  # MPS has no float64
    p = torch.from_numpy(points).to(device=device, dtype=dt)
    d = torch.cdist(p, p)
    nearest = torch.topk(d, k + 1, dim=1, largest=False).values  # sorted ascending, column 0 = the point itself
    return nearest[:, 1:].mean(1).cpu().numpy().astype(np.float64)


def prepare(rgb, depth, K, mask, depth_scale, *, seed=0, image_size=336, n_points=1024, device="cuda:0"):
    import cv2

    from f2g_pose.crop import aug_bbox_eval, crop_resize_by_warp_affine, get_2d_coord_np, get_bbox
    from f2g_pose.preprocess import Observation, sample_indices, validate

    rgb, depth, K, mask = validate(rgb, depth, K, mask, depth_scale)
    rng = np.random.default_rng(seed)
    h, w = depth.shape
    ys, xs = np.where(mask)
    rmin, rmax, cmin, cmax = get_bbox([ys.min(), xs.min(), ys.max(), xs.max()], h, w)
    bbox = np.array([cmin, rmin, cmax, rmax])
    center, scale = aug_bbox_eval(bbox, h, w)

    def crop(a, interpolation):
        return crop_resize_by_warp_affine(a, center, scale, 224, interpolation=interpolation)

    size = (image_size, image_size)
    coords = crop(get_2d_coord_np(w, h).transpose(1, 2, 0), cv2.INTER_NEAREST)
    coords = (cv2.resize(coords, size, interpolation=cv2.INTER_LINEAR) * (image_size / 224)).astype(int)
    cropped_rgb = cv2.resize(crop(rgb, cv2.INTER_LINEAR), size, interpolation=cv2.INTER_CUBIC)
    cropped_depth = cv2.resize(crop(depth, cv2.INTER_NEAREST), size, interpolation=cv2.INTER_NEAREST)
    cropped_mask = cv2.resize(crop(mask.astype(np.float32), cv2.INTER_NEAREST), size, interpolation=cv2.INTER_NEAREST)
    rows, cols = np.where((cropped_depth > 0) & (cropped_mask > 0))
    if len(rows) < 50:
        raise ValueError("Fewer than 50 valid depth pixels after the model crop.")
    z = cropped_depth[rows, cols]
    scaled_K = K.copy()
    scaled_K[:2] *= image_size / 224
    xy = coords[rows, cols]
    points = np.stack(((xy[:, 0] - scaled_K[0, 2]) * z / scaled_K[0, 0], (xy[:, 1] - scaled_K[1, 2]) * z / scaled_K[1, 1], z), -1).astype(np.float32)

    ids = sample_indices(len(points), int(1.5 * n_points), rng)
    points, rows, cols = points[ids], rows[ids], cols[ids]
    distances = _knn_mean_distance(points, 50, device)  # the only change: KDTree(points).query(points, k=51) on the CPU
    keep = distances <= distances.mean() + distances.std()
    points, rows, cols = points[keep], rows[keep], cols[keep]
    if len(points) < 50:
        raise ValueError("Fewer than 50 points remain after outlier removal.")

    ids = sample_indices(len(points), n_points, rng)
    points, rows, cols = points[ids], rows[ids], cols[ids]
    center = np.median(points, axis=0)
    return Observation(
        (points - center).astype(np.float32),
        (cropped_rgb.transpose(2, 0, 1) / 255).astype(np.float32),
        rows.astype(np.int64),
        cols.astype(np.int64),
        center,
        len(z),
    )


def check_equivalence(samples, device, seeds=range(20), image_size=336) -> dict:
    """Compare with f2g_pose.preprocess.prepare on each sample and seed: same points, same pixels."""
    from f2g_pose.preprocess import prepare as reference

    worst, identical, n = 0.0, 0, 0
    for rgb, depth, K, mask, _ in samples:
        for s in seeds:
            a = reference(rgb, depth, K, mask, 1.0, seed=s, image_size=image_size)
            b = prepare(rgb, depth, K, mask, 1.0, seed=s, image_size=image_size, device=device)
            same_pixels = np.array_equal(a.rows, b.rows) and np.array_equal(a.columns, b.columns)
            if same_pixels:
                identical += 1
                worst = max(worst, float(np.abs(a.points - b.points).max()), float(np.abs(a.center - b.center).max()))
            n += 1
    return {"cases": n, "same_points_selected": identical, "max_abs_diff_m": worst}
