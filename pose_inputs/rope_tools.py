"""CPU-only tools that turn ROPE (Omni6DPose) frames into F2G-Pose inputs.

Subcommands
  sample  one object -> rgb.png, depth.npy (float32 meters), mask.png (0/255), K.txt,
          input.json, gt.json, checks.json, SHA256SUMS (same format as
          models/F2G-Pose/examples/rope)
  subset  a ROPE root -> sample_manifest.jsonl (the format `f2g-pose eval --manifest`
          reads), excluded.jsonl, gt.jsonl, subset_info.json, SHA256SUMS
  verify  re-check a SHA256SUMS file

Only cutoop, numpy, Pillow and OpenCV are needed; no GPU, torch or f2g_pose import.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')  # before cv2 is imported

import numpy as np
from PIL import Image
from cutoop.data_loader import Dataset

SCHEMA = 'rope-f2g-inputs/1'
FILES = dict(rgb='color.png', depth='depth.exr', mask='mask.exr', meta='meta.json')
PRUNED = 'PRUNED.json'  # marker left in a sequence folder by `prune`


class SampleError(ValueError):
    """A frame or object that cannot become a valid F2G input; recorded, never skipped."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pixel_sha256(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(f'{a.dtype}{a.shape}'.encode() + a.tobytes()).hexdigest()


def manifest_text(records):
    # Identical serialization to f2g_pose.data.manifest_text.
    return ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in records)


def frame_files(root, frame):
    prefix = Path(root) / frame
    files = {k: Path(str(prefix) + v) for k, v in FILES.items()}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise SampleError('missing file(s): ' + ', '.join(missing))
    return files


def load_frame(root, frame):
    files = frame_files(root, frame)
    try:
        rgb = Dataset.load_color(str(files['rgb']))
        depth = Dataset.load_depth(str(files['depth']))
        mask = Dataset.load_mask(str(files['mask']))
        meta = Dataset.load_meta(str(files['meta']))
    except Exception as exc:  # cv2 returns None on unreadable files -> TypeError
        raise SampleError(f'unreadable frame {frame}: {type(exc).__name__}: {exc}') from exc
    return rgb, depth, mask, meta, files


def scaled_K(meta, rgb_shape):
    """Frame intrinsics scaled to the RGB resolution, as F2G's PoseDataset does."""
    intr = meta.camera.intrinsics
    factor = rgb_shape[0] / intr.height
    if not np.isclose(rgb_shape[1] / intr.width, factor):
        raise SampleError(f'intrinsics {intr.width}x{intr.height} and RGB '
                          f'{rgb_shape[1]}x{rgb_shape[0]} have different aspect ratios')
    K = np.array([[intr.fx * factor, 0, intr.cx * factor],
                  [0, intr.fy * factor, intr.cy * factor], [0, 0, 1]], dtype=np.float32)
    return K, float(factor), dict(width=intr.width, height=intr.height, fx=intr.fx,
                                  fy=intr.fy, cx=intr.cx, cy=intr.cy)


def find_object(meta, object_id, mask_id):
    for obj in meta.objects:
        if str(obj.meta.oid) == object_id and int(obj.mask_id) == int(mask_id):
            return obj
    raise SampleError(f'object {object_id} with mask id {mask_id} not in frame metadata')


def ground_truth(obj):
    return dict(object_id=str(obj.meta.oid), mask_id=int(obj.mask_id),
                class_label=int(obj.meta.class_label), class_name=obj.meta.class_name,
                quaternion_wxyz=[float(v) for v in obj.quaternion_wxyz],
                translation_m=[float(v) for v in obj.translation],
                bbox_side_len_m=[float(v) for v in obj.meta.bbox_side_len],
                frame='camera (object-to-camera transform, meters)')


def check_object(rgb, depth, mask, K, obj, min_pixels=50):
    """Shape/unit/alignment checks. Returns (checks, failures, warnings).

    failures: the input is wrong (shapes, units, invalid metadata).
    warnings: legitimate but unusual (occluded object, far background pixels, tiny mask).
    """
    failures, warnings = [], []
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        failures.append(f'rgb must be HxWx3 uint8, got {rgb.shape} {rgb.dtype}')
    if depth.shape != rgb.shape[:2] or mask.shape != rgb.shape[:2]:
        failures.append(f'shape mismatch rgb {rgb.shape[:2]} depth {depth.shape} mask {mask.shape}')
        return dict(), failures, warnings
    sel = mask == obj.mask_id
    pixels = int(sel.sum())
    finite = np.isfinite(depth)
    valid = finite & (depth > 0)
    obj_depth = depth[sel & valid]
    t = np.asarray(obj.translation, dtype=np.float64)
    checks = dict(
        image_hw=list(rgb.shape[:2]), depth_dtype=str(depth.dtype),
        depth_valid_fraction=float(valid.mean()),
        depth_nonfinite_pixels=int((~finite).sum()), depth_zero_pixels=int((depth == 0).sum()),
        depth_min_m=float(depth[valid].min()) if valid.any() else None,
        depth_max_m=float(depth[valid].max()) if valid.any() else None,
        mask_pixels=pixels, mask_valid_depth_fraction=float(obj_depth.size / max(pixels, 1)),
        object_median_depth_m=float(np.median(obj_depth)) if obj_depth.size else None,
        gt_translation_z_m=float(t[2]),
    )
    if pixels < min_pixels:
        warnings.append(f'mask has {pixels} pixels (< {min_pixels})')
    if not obj_depth.size:
        failures.append('no valid depth inside the mask')
    else:
        # Metric units and RGB/depth alignment: the object's surface depth must lie
        # within one object size of the GT centre depth.
        size = float(max(obj.meta.bbox_side_len))
        gap = abs(checks['object_median_depth_m'] - t[2])
        checks['median_depth_minus_gt_z_m'] = float(checks['object_median_depth_m'] - t[2])
        if gap > size:
            failures.append(f'median masked depth differs from GT z by {gap:.3f} m '
                            f'(> object size {size:.3f} m): units or alignment wrong')
    if checks['depth_max_m'] is not None and checks['depth_max_m'] > 20:
        # A few far background pixels are normal; object-level depth decides the units.
        warnings.append(f'frame depth max {checks["depth_max_m"]:.1f} m (far background pixels)')
    # The GT centre usually projects inside the mask box; occluded objects may not.
    if pixels and t[2] > 0:
        u, v = (K @ t)[:2] / t[2]
        ys, xs = np.nonzero(sel)
        margin = 0.25 * max(np.ptp(xs) + 1, np.ptp(ys) + 1)
        inside = (xs.min() - margin <= u <= xs.max() + margin and
                  ys.min() - margin <= v <= ys.max() + margin)
        # Distance from the projected centre to the mask box, against the object's
        # projected size: a visible part of an occluded object stays within one size.
        gap_px = float(np.hypot(max(xs.min() - u, 0, u - xs.max()), max(ys.min() - v, 0, v - ys.max())))
        size_px = float(K[0, 0] * max(obj.meta.bbox_side_len) / t[2])
        checks.update(gt_center_projection_px=[float(u), float(v)],
                      mask_bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                      gt_center_in_mask_bbox=bool(inside), center_to_mask_box_px=gap_px,
                      object_projected_size_px=size_px)
        if gap_px > size_px:
            failures.append(f'GT centre is {gap_px:.0f} px from the mask box (> object size '
                            f'{size_px:.0f} px): pose/mask/K misaligned')
        elif not inside:
            warnings.append('GT centre projects outside the mask box (likely occlusion)')
    if not obj.is_valid:
        failures.append('metadata is_valid=false')
    checks['passed'] = not failures
    checks['warnings'] = warnings
    return checks, failures, warnings


def record_for(frame, obj):
    return dict(frame=frame, object_id=str(obj.meta.oid), mask_id=int(obj.mask_id),
                class_label=int(obj.meta.class_label), class_name=obj.meta.class_name)


def write_sums(out, extra=()):
    """SHA256SUMS of every output file plus 'source' lines for raw inputs."""
    lines = [f'{sha256(p)}  {p.relative_to(out)}\n' for p in sorted(out.rglob('*'))
             if p.is_file() and p.name != 'SHA256SUMS']
    (out / 'SHA256SUMS').write_text(''.join(lines))
    return lines


def make_sample(root, frame, object_id, mask_id, out):
    root, out = Path(root), Path(out)
    rgb, depth, mask, meta, files = load_frame(root, frame)
    obj = find_object(meta, object_id, mask_id)
    K, factor, raw_intr = scaled_K(meta, rgb.shape)
    checks, failures, warnings = check_object(rgb, depth, mask, K, obj)
    if failures:
        raise SampleError('; '.join(failures))
    if warnings:
        print('warning: ' + '; '.join(warnings), file=sys.stderr)
    out.mkdir(parents=True, exist_ok=True)
    binary = (mask == obj.mask_id).astype(np.uint8) * 255
    Image.fromarray(rgb).save(out / 'rgb.png')
    np.save(out / 'depth.npy', depth.astype(np.float32))
    Image.fromarray(binary).save(out / 'mask.png')
    np.savetxt(out / 'K.txt', K)
    record = record_for(frame, obj)
    (out / 'sample_manifest.jsonl').write_text(manifest_text([record]))
    (out / 'input.json').write_text(json.dumps(dict(
        sample=record, depth_scale=1.0, depth_unit='meters', channel_order='RGB',
        mask_values=[0, 255],
        alignment='RGB, depth and instance mask from the same ROPE frame'), indent=2) + '\n')
    (out / 'gt.json').write_text(json.dumps(ground_truth(obj), indent=2) + '\n')
    (out / 'checks.json').write_text(json.dumps(dict(
        schema=SCHEMA, checks=checks, intrinsics_raw=raw_intr, intrinsics_scale=factor,
        # PNG bytes depend on the Pillow/zlib version; decoded pixels must not.
        pixel_sha256=dict(rgb=pixel_sha256(rgb), mask=pixel_sha256(binary)),
        mask_source='ROPE ground-truth instance mask (mask.exr), not SAM, not YOLO',
        source=dict(data_root=str(root), frame=frame,
                    files={k: dict(path=str(p.relative_to(root)), sha256=sha256(p))
                           for k, p in files.items()})), indent=2) + '\n')
    write_sums(out)
    return record, checks


def build_subset(root, object_meta, out, every=50, max_frames_per_sequence=None,
                 max_objects=None, sequences=None):
    """Deterministic subset: sorted sequences, every Nth sorted frame, all valid objects.

    Every candidate object is either in the manifest or in excluded.jsonl with a reason.
    """
    root, out = Path(root), Path(out)
    known = set(json.loads(Path(object_meta).read_text())['instance_dict'])
    seq_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if sequences:
        seq_dirs = [p for p in seq_dirs if p.name in set(sequences)]
        if len(seq_dirs) != len(set(sequences)):
            raise SampleError(f'sequence(s) not found under {root}')
    pruned = [p.name for p in seq_dirs if (p / PRUNED).exists()]
    if pruned and (every != 1 or max_frames_per_sequence):
        # Sampling selects by position in the frame list, so on a pruned folder it would
        # silently pick a different, much smaller set of frames.
        raise SampleError(
            f'sequence(s) {", ".join(pruned)} were pruned (see {PRUNED}); frame sampling '
            'would pick the wrong frames. Re-download them with fetch_rope_scenes.py, '
            'or use --every 1 to rebuild from the kept frames.')
    records, excluded, gts, sources, flagged = [], [], [], {}, []
    frames_seen = warned = 0
    for seq in seq_dirs:
        frames = sorted(str(p.relative_to(root))[:-len('color.png')]
                        for p in seq.glob('*_color.png'))[::every]
        if max_frames_per_sequence:
            frames = frames[:max_frames_per_sequence]
        for frame in frames:
            frames_seen += 1
            try:
                rgb, depth, mask, meta, files = load_frame(root, frame)
                K, _, _ = scaled_K(meta, rgb.shape)
            except SampleError as exc:
                excluded.append(dict(frame=frame, reason=str(exc)))
                continue
            for key, p in files.items():
                sources[str(p.relative_to(root))] = sha256(p)
            for obj in meta.objects:
                rec = record_for(frame, obj)
                if str(obj.meta.oid) not in known:
                    excluded.append(dict(**rec, reason='object absent from object metadata'))
                    continue
                # Exclude exactly what F2G excludes (invalid metadata); every other check
                # is recorded in gt.jsonl so the manifest stays comparable with F2G runs.
                if not obj.is_valid:
                    excluded.append(dict(**rec, reason='metadata is_valid=false'))
                    continue
                checks, failures, warnings = check_object(rgb, depth, mask, K, obj)
                if failures:
                    flagged.append(dict(**rec, failures=failures))
                if warnings:
                    warned += 1
                records.append(rec)
                gts.append({**rec, **ground_truth(obj), 'checks': checks})
                if max_objects and len(records) >= max_objects:
                    break
            if max_objects and len(records) >= max_objects:
                break
        if max_objects and len(records) >= max_objects:
            break
    out.mkdir(parents=True, exist_ok=True)
    text = manifest_text(records)
    (out / 'sample_manifest.jsonl').write_text(text)
    (out / 'excluded.jsonl').write_text(manifest_text(excluded))
    (out / 'gt.jsonl').write_text(manifest_text(gts))
    info = dict(
        schema=SCHEMA, data_root=str(root), object_meta=str(object_meta),
        object_meta_sha256=sha256(object_meta),
        selection=dict(rule='sorted sequences; every Nth sorted frame; every object in frame',
                       every=every, max_frames_per_sequence=max_frames_per_sequence,
                       max_objects=max_objects, sequences=[p.name for p in seq_dirs]),
        counts=dict(sequences=len(seq_dirs), frames=frames_seen, objects=len(records),
                    excluded=len(excluded), flagged_failures=len(flagged),
                    with_warnings=warned),
        flagged=flagged,
        manifest_sha256=hashlib.sha256(text.encode()).hexdigest(),
        is_full_test=False, source_files_sha256=dict(sorted(sources.items())),
        eval_command=('f2g-pose eval --checkpoint weights/f2g-pose.pt '
                      f'--data-root {root} --object-meta {object_meta} --split rope '
                      f'--protocol full --manifest {out / "sample_manifest.jsonl"} '
                      '--batch-size 1 --workers 0 --metric-workers 1 --output <new dir>'))
    (out / 'subset_info.json').write_text(json.dumps(info, indent=2) + '\n')
    write_sums(out)
    return info


def prune(root, manifest, dry_run=False):
    """Delete the frames of a ROPE root that a manifest does not use.

    Writes <sequence>/PRUNED.json so later `subset` sampling refuses to run there.
    """
    root = Path(root)
    keep = {json.loads(l)['frame'] for l in Path(manifest).read_text().splitlines() if l}
    seqs = {f.split('/')[0] for f in keep}
    report = {}
    for seq in sorted(seqs):
        d = root / seq
        if not d.is_dir():
            raise SampleError(f'sequence {seq} of the manifest is missing under {root}')
        kept_frames = sorted(f for f in keep if f.startswith(seq + '/'))
        missing = [f for f in kept_frames if not (root / (f + 'color.png')).is_file()]
        if missing:
            raise SampleError(f'manifest frame(s) missing, nothing deleted: {missing[:3]}')
        drop = [p for p in d.iterdir() if p.is_file() and p.name != PRUNED
                and f'{seq}/{p.name.split("_")[0]}_' not in keep]
        total = len({p.name.split('_')[0] for p in d.glob('*_color.png')})
        report[seq] = dict(frames_before=total, frames_kept=len(kept_frames), files_deleted=len(drop))
        if dry_run:
            continue
        for p in drop:
            p.unlink()
        previous = json.loads((d / PRUNED).read_text()) if (d / PRUNED).exists() else {}
        (d / PRUNED).write_text(json.dumps(dict(
            schema=SCHEMA, manifest=str(manifest),
            manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
            frames_before=previous.get('frames_before', total), frames_kept=kept_frames),
            indent=2) + '\n')
    return report


def compare(manifest, reference, sequences=None):
    """Compare a manifest with a reference one restricted to the same sequences."""
    def rows(path):
        return [l for l in Path(path).read_text().splitlines() if l]
    mine = rows(manifest)
    seqs = set(sequences) if sequences else {json.loads(l)['frame'].split('/')[0] for l in mine}
    ref = [l for l in rows(reference) if json.loads(l)['frame'].split('/')[0] in seqs]
    return dict(sequences=sorted(seqs), mine=len(mine), reference=len(ref),
                identical=mine == ref, only_mine=sorted(set(mine) - set(ref))[:5],
                only_reference=sorted(set(ref) - set(mine))[:5])


def gt_affine(obj):
    """Same float32 4x4 object-to-camera matrix as f2g_pose.data.PoseDataset."""
    from scipy.spatial.transform import Rotation
    q = obj.quaternion_wxyz
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().astype(np.float32)
    T[:3, 3] = np.array(obj.translation, np.float32)
    return T


def compare_gt(root, reference, parts_dir, sequences, batch_size=32):
    """Compare our meta.json GT with the gt_affine/gt_size an F2G run saved in parts/*.npz.

    Row i of the run's manifest is row i % batch_size of part i // batch_size (valid when
    the run excluded nothing, so no batch was shortened).
    """
    rows = [json.loads(l) for l in Path(reference).read_text().splitlines() if l]
    seqs = set(sequences)
    checked, mismatches, max_abs = 0, [], 0.0
    parts = {}
    for i, rec in enumerate(rows):
        if rec['frame'].split('/')[0] not in seqs:
            continue
        n = i // batch_size
        if n not in parts:
            parts[n] = np.load(Path(parts_dir) / f'{n:06d}.npz', allow_pickle=False)
        part, j = parts[n], i % batch_size
        meta = Dataset.load_meta(str(frame_files(root, rec['frame'])['meta']))
        obj = find_object(meta, rec['object_id'], rec['mask_id'])
        T, size = gt_affine(obj), np.array(obj.meta.bbox_side_len, np.float32)
        diff = max(float(np.abs(T - part['gt_affine'][j]).max()),
                   float(np.abs(size - part['gt_size'][j]).max()))
        max_abs = max(max_abs, diff)
        same = (np.array_equal(T, part['gt_affine'][j]) and np.array_equal(size, part['gt_size'][j])
                and int(part['labels'][j]) == rec['class_label'])
        checked += 1
        if not same:
            mismatches.append(dict(index=i, **rec, max_abs_diff=diff))
    return dict(sequences=sorted(seqs), checked=checked, bit_identical=checked - len(mismatches),
                mismatches=mismatches[:10], max_abs_diff=max_abs)


def verify(directory):
    directory = Path(directory)
    bad = []
    for line in (directory / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        p = directory / name
        if not p.is_file() or sha256(p) != digest:
            bad.append(name)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--data-root', required=True, help='ROPE root that contains <sequence>/<frame>_*')
    s.add_argument('--frame', required=True, help='e.g. 000157/000800_')
    s.add_argument('--object-id', required=True)
    s.add_argument('--mask-id', type=int, required=True)
    s.add_argument('--out', required=True)
    b = sub.add_parser('subset')
    b.add_argument('--data-root', required=True)
    b.add_argument('--object-meta', required=True, help='Meta/real_obj_meta.json')
    b.add_argument('--every', type=int, default=50, help='keep every Nth frame per sequence')
    b.add_argument('--max-frames-per-sequence', type=int)
    b.add_argument('--max-objects', type=int)
    b.add_argument('--sequences', nargs='*')
    b.add_argument('--out', required=True)
    v = sub.add_parser('verify')
    v.add_argument('dir')
    c = sub.add_parser('compare', help='manifest vs a reference manifest on the same sequences')
    c.add_argument('manifest')
    c.add_argument('reference')
    c.add_argument('--sequences', nargs='*')
    g = sub.add_parser('compare-gt', help='our GT vs gt_affine/gt_size saved by an F2G eval run')
    g.add_argument('--data-root', required=True)
    g.add_argument('--reference', required=True, help="the run's candidate_manifest.jsonl")
    g.add_argument('--parts', required=True, help="the run's parts/ directory")
    g.add_argument('--sequences', nargs='+', required=True)
    g.add_argument('--batch-size', type=int, default=32)
    pr = sub.add_parser('prune', help='delete frames a manifest does not use, leave PRUNED.json')
    pr.add_argument('--data-root', required=True)
    pr.add_argument('--manifest', required=True)
    pr.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'prune':
        try:
            print(json.dumps(prune(a.data_root, a.manifest, a.dry_run), indent=2))
        except SampleError as exc:
            print(f'error: {exc}', file=sys.stderr)
            return 2
        return 0
    if a.cmd == 'compare-gt':
        result = compare_gt(a.data_root, a.reference, a.parts, a.sequences, a.batch_size)
        print(json.dumps(result, indent=2))
        return 0 if result['checked'] and not result['mismatches'] else 1
    if a.cmd == 'compare':
        result = compare(a.manifest, a.reference, a.sequences)
        print(json.dumps(result, indent=2))
        return 0 if result['identical'] else 1
    try:
        if a.cmd == 'sample':
            rec, checks = make_sample(a.data_root, a.frame, a.object_id, a.mask_id, a.out)
            print(json.dumps(dict(record=rec, checks=checks), indent=2))
        elif a.cmd == 'subset':
            info = build_subset(a.data_root, a.object_meta, a.out, a.every,
                                a.max_frames_per_sequence, a.max_objects, a.sequences)
            print(json.dumps(info['counts']))
        else:
            bad = verify(a.dir)
            print('OK' if not bad else 'FAILED: ' + ', '.join(bad))
            return 1 if bad else 0
    except SampleError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
