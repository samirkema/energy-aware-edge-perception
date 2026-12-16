"""Same-frame object batches and strict, index-preserving pose diagnostics."""
from collections import Counter
import numpy as np


def frame_batches(records, capacity):
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
        raise ValueError('Batch capacity must be a positive integer')
    frames, seen = {}, set()
    for index, record in enumerate(records):
        identity = (record['frame'], record['object_id'], record['mask_id'])
        if identity in seen:
            raise ValueError('Duplicate frame/object/mask identity')
        seen.add(identity)
        frames.setdefault(record['frame'], []).append(index)
    if not frames:
        raise ValueError('Empty object manifest')
    return [indices[start:start + capacity] for indices in frames.values()
            for start in range(0, len(indices), capacity)]


def occupancy(records, capacity):
    batches = frame_batches(records, capacity)
    return dict(capacity=capacity, objects=len(records), frames=len({r['frame'] for r in records}),
                calls=len(batches), actual_batch_sizes=dict(sorted(Counter(map(len, batches)).items())),
                maximum_actual_batch=max(map(len, batches)),
                full_capacity_calls=sum(len(b) == capacity for b in batches))


def decode_arrays(rotation, translation, size, centers):
    """Decode every object with its own center, as the official evaluator does."""
    rotation, translation, size, centers = map(np.asarray, (rotation, translation, size, centers))
    count = len(centers)
    if (rotation.shape != (count, 3, 3) or translation.shape != (count, 3)
            or size.shape != (count, 3) or centers.shape != (count, 3)):
        raise ValueError('Unexpected batched pose/size dimensions')
    if not all(np.isfinite(x).all() for x in (rotation, translation, size, centers)):
        raise ValueError('Nonfinite batched pose/size')
    affine = np.tile(np.eye(4, dtype=np.float32), (count, 1, 1))
    affine[:, :3, :3] = rotation
    affine[:, :3, 3] = translation + centers
    return dict(pred_affine=affine, pred_size=size)


def strict_comparison(reference, candidate):
    fields = {}
    for key in ('pred_affine', 'pred_size'):
        a, b = np.asarray(reference[key]), np.asarray(candidate[key])
        if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
            fields[key] = dict(passed=False, reason='shape mismatch, empty or nonfinite array')
            continue
        close = np.isclose(a, b, rtol=1e-4, atol=1e-5)
        fields[key] = dict(passed=bool(close.all()), max_abs_difference=float(np.max(np.abs(a-b))),
                           failed_object_indices=np.flatnonzero(~close.reshape(len(a), -1).all(1)).tolist())
    return dict(passed=all(v['passed'] for v in fields.values()), fields=fields, rtol=1e-4, atol=1e-5)
