"""AgiBot World 2026 (LeRobot v2.1 layout) head RGB-D stream -> F2G-Pose inputs. CPU only.

Subcommands
  audit   one episode: files + SHA-256, frame counts, timestamps, depth units/invalid values,
          intrinsics, and the RGB<->depth registration fit -> agibot_audit.json
  sample  one frame -> rgb.png (undistorted), depth.npy (float32 m, registered to RGB),
          K.txt, mask.png (automatic demo mask, NOT ground truth), input.json, checks.json

Findings this code relies on (task_69701/01, episode 0; see pose_inputs/README.md):
  * top_head: AV1 640x400 RGB; head_depth: one 16-bit PNG per MP4 sample (gray16be, mm).
    OpenCV truncates that depth to 8 bits, so depth is read with mp4_samples instead.
  * head_front_rgb and head_front_depth share one serial number but have different
    intrinsics and no published extrinsics; depth is NOT registered to RGB. A horizontal
    baseline is fitted from image edges (`fit_baseline`); rotation is assumed identity.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mp4_samples  # noqa: E402

SCHEMA = 'agibot-f2g-inputs/1'
RGB_KEY, DEPTH_KEY = 'observation.images.top_head', 'observation.images.head_depth'
DEPTH_INVALID = (0, 65535)
MM = 0.001


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def K_of(c):
    return np.array([[c['Fx'], 0, c['Cx']], [0, c['Fy'], c['Cy']], [0, 0, 1]], dtype=np.float64)


def dist_of(c):
    return np.array([c.get(k, 0.0) for k in ('k1', 'k2', 'p1', 'p2', 'k3')], dtype=np.float64)


class Episode:
    """Paired head RGB / raw depth frames of one episode, by frame index."""

    def __init__(self, root, episode, info=None):
        self.root, self.episode = Path(root), int(episode)
        self.info = info or json.loads((self.root / 'meta/info.json').read_text())
        chunk = self.episode // self.info.get('chunks_size', 1000)
        def video(key):
            return self.root / self.info['video_path'].format(
                episode_chunk=chunk, video_key=key, episode_index=self.episode)
        self.rgb_path, self.depth_path = video(RGB_KEY), video(DEPTH_KEY)
        feat = self.info['features']
        if not feat[DEPTH_KEY]['video_info'].get('video.is_depth_map'):
            raise ValueError(f'{DEPTH_KEY} is not flagged as a depth map')
        self.depth_track = mp4_samples.video_track(self.depth_path)
        self.rgb_track = mp4_samples.video_track(self.rgb_path)
        cams = self.info['camera_parameters'][str(self.episode)]
        self.cam_rgb, self.cam_depth = cams['intrinsic_head_front_rgb'], cams['intrinsic_head_front_depth']
        self.K_rgb, self.dist_rgb = K_of(self.cam_rgb), dist_of(self.cam_rgb)
        self.K_depth = K_of(self.cam_depth)
        if np.any(dist_of(self.cam_depth)):
            raise ValueError('depth camera has distortion; registration assumes none')

    def __len__(self):
        return len(self.depth_track)

    def depth_raw(self, i):
        data = self.depth_track.sample(i)
        if not data.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError(f'depth sample {i} is not a PNG')
        d = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None or d.dtype != np.uint16 or d.ndim != 2:
            raise ValueError(f'depth sample {i} is not single-channel uint16')
        return d

    def frames(self, indices=None):
        """Yield (i, t_rgb_s, t_depth_s, rgb uint8 RGB-order, raw depth uint16 mm)."""
        wanted = None if indices is None else set(indices)
        last = len(self) - 1 if wanted is None else max(wanted)
        cap = cv2.VideoCapture(str(self.rgb_path))
        try:
            for i in range(last + 1):
                ok, bgr = cap.read()  # AV1 has inter-frame deps: decode sequentially
                if not ok:
                    raise ValueError(f'RGB video ended at frame {i}')
                if wanted is None or i in wanted:
                    yield (i, self.rgb_track.pts[i], self.depth_track.pts[i],
                           bgr[:, :, ::-1].copy(), self.depth_raw(i))
        finally:
            cap.release()


def register_depth(raw, K_depth, K_rgb, baseline_m, shape=None, dist_rgb=None):
    """Reproject raw depth (mm) into the RGB camera; returns float32 meters, 0 = invalid.

    Model: depth camera = RGB camera translated by `baseline_m` along x, no rotation.
    With dist_rgb=None the target is the undistorted (pinhole K_rgb) RGB image.
    The nearest surface wins when several depth pixels land on one RGB pixel.
    """
    h, w = shape or raw.shape
    v, u = np.nonzero((raw != DEPTH_INVALID[0]) & (raw != DEPTH_INVALID[1]))
    Z = raw[v, u].astype(np.float64) * MM
    X = (u - K_depth[0, 2]) * Z / K_depth[0, 0] + baseline_m
    Y = (v - K_depth[1, 2]) * Z / K_depth[1, 1]
    if dist_rgb is None:
        ur = K_rgb[0, 0] * X / Z + K_rgb[0, 2]
        vr = K_rgb[1, 1] * Y / Z + K_rgb[1, 2]
    else:
        p = cv2.projectPoints(np.stack([X, Y, Z], 1), np.zeros(3), np.zeros(3), K_rgb, dist_rgb)[0][:, 0]
        ur, vr = p[:, 0], p[:, 1]
    ur, vr = np.round(ur).astype(int), np.round(vr).astype(int)
    ok = (ur >= 0) & (ur < w) & (vr >= 0) & (vr < h)
    out = np.zeros((h, w), np.float32)
    order = np.argsort(-Z[ok])  # far first, near overwrites
    out[vr[ok][order], ur[ok][order]] = Z[ok][order]
    return out


def _depth_edges(depth_m):
    valid = (depth_m > 0).astype(np.uint8)
    d = cv2.morphologyEx(depth_m, cv2.MORPH_CLOSE, np.ones((3, 3)))
    g = np.hypot(cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3))
    e = (g > 0.15) & (cv2.erode(valid, np.ones((5, 5))) > 0)
    e[:20], e[-20:], e[:, :20], e[:, -20:] = False, False, False, False
    return e


def edge_distance(rgb, depth_m):
    """Mean distance (px, capped at 10) from depth discontinuities to RGB Canny edges."""
    edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 60, 150)
    dt = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(_depth_edges(depth_m))
    return float(np.mean(np.minimum(dt[ys, xs], 10))) if ys.size else float('nan')


def fit_baseline(ep, indices, candidates=np.arange(-0.06, 0.0605, 0.005)):
    """Grid-search the x baseline that best aligns depth edges with RGB edges."""
    frames = [(rgb, raw) for _, _, _, rgb, raw in ep.frames(indices)]
    scores = {}
    for b in candidates:
        b = round(float(b), 4)
        scores[b] = float(np.mean([edge_distance(rgb, register_depth(raw, ep.K_depth, ep.K_rgb, b,
                                                                     dist_rgb=ep.dist_rgb))
                                   for rgb, raw in frames]))
    best = min(scores, key=scores.get)
    return best, scores


def table_plane(depth_m, K, ring):
    """Least-squares plane z = a x + b y + c over 3D points of `ring`, with 2 rounds of
    outlier rejection. Returns (normal, d) with normal pointing to the camera."""
    v, u = np.nonzero(ring & (depth_m > 0))
    Z = depth_m[v, u].astype(np.float64)
    P = np.stack([(u - K[0, 2]) * Z / K[0, 0], (v - K[1, 2]) * Z / K[1, 1], Z], 1)
    keep = np.ones(len(P), bool)
    for _ in range(3):
        A = np.c_[P[keep, :2], np.ones(keep.sum())]
        coef, *_ = np.linalg.lstsq(A, P[keep, 2], rcond=None)
        r = P[:, 2] - np.c_[P[:, :2], np.ones(len(P))] @ coef
        keep = np.abs(r) < max(3 * np.median(np.abs(r[keep])), 0.005)
    n = np.array([-coef[0], -coef[1], 1.0])
    n /= np.linalg.norm(n)
    d = -n[2] * coef[2]
    if n @ np.array([0, 0, -1.0]) < 0:  # point towards the camera (camera at origin)
        n, d = -n, -d
    return n, d, int(keep.sum())


def demo_mask(depth_m, K, box_xyxy, min_height_m=0.01, ring_px=25):
    """Automatic demo mask: pixels inside a box that rise above the supporting plane.

    The plane is fitted on a ring around the box. Largest connected component is kept.
    This is NOT a ground-truth mask; it depends on the box and on depth quality.
    """
    h, w = depth_m.shape
    x0, y0, x1, y1 = [int(round(c)) for c in box_xyxy]
    inner = np.zeros((h, w), bool)
    inner[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = True
    outer = np.zeros((h, w), bool)
    outer[max(y0 - ring_px, 0):min(y1 + ring_px, h), max(x0 - ring_px, 0):min(x1 + ring_px, w)] = True
    n, d, inliers = table_plane(depth_m, K, outer & ~inner)
    v, u = np.nonzero(inner & (depth_m > 0))
    Z = depth_m[v, u].astype(np.float64)
    P = np.stack([(u - K[0, 2]) * Z / K[0, 0], (v - K[1, 2]) * Z / K[1, 1], Z], 1)
    height = P @ n + d
    m = np.zeros((h, w), np.uint8)
    m[v[height > min_height_m], u[height > min_height_m]] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if count <= 1:
        raise ValueError('no pixel rises above the fitted plane inside the box')
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == keep).astype(np.uint8) * 255, dict(plane_inliers=inliers,
                                                         plane_normal=n.tolist(), plane_d_m=float(d))


def vlm_box(info, episode, frame, shape):
    """The VLM bbox annotated at exactly `frame`, in pixels, with its provenance."""
    ann = info['affordance_annotations']['episodes'][str(episode)]
    for seg in ann['segments']:
        for f in seg['frames']:
            b = f['modalities'].get('bbox', {})
            if f['frame_index'] == frame and b.get('found'):
                h, w = shape
                x0, y0, x1, y1 = b['bbox_xyxy_norm']
                return [x0 * w, y0 * h, x1 * w, y1 * h], dict(
                    target=b.get('target'), instruction=seg['instruction'],
                    vlm_model=f.get('brush', {}).get('vlm_model'), camera_key=ann['camera_key'])
    raise ValueError(f'no VLM bbox found at frame {frame} of episode {episode}')


def audit(root, episode, out, fit_frames=(0, 300, 600, 900, 1200), stat_every=50):
    ep = Episode(root, episode)
    feat = ep.info['features']
    rgb_pts, depth_pts = np.array(ep.rgb_track.pts), np.array(ep.depth_track.pts)
    issues = []
    if len(rgb_pts) != len(depth_pts):
        issues.append(f'frame count differs: rgb {len(rgb_pts)} vs depth {len(depth_pts)}')
    n = min(len(rgb_pts), len(depth_pts))
    episodes = [json.loads(l) for l in (ep.root / 'meta/episodes.jsonl').read_text().splitlines() if l]
    length = next(e['length'] for e in episodes if e['episode_index'] == ep.episode)
    if length != n:
        issues.append(f'episodes.jsonl length {length} != video frames {n}')
    stats = dict(zero=0, sat=0, px=0)
    values = []
    for i in range(0, len(ep), stat_every):
        raw = ep.depth_raw(i)
        stats['zero'] += int((raw == 0).sum())
        stats['sat'] += int((raw == 65535).sum())
        stats['px'] += raw.size
        ok = raw[(raw > 0) & (raw < 65535)]
        values.append(ok[::50])
    values = np.concatenate(values)
    best, scores = fit_baseline(ep, [i for i in fit_frames if i < len(ep)])
    report = dict(
        schema=SCHEMA, root=str(root), episode=ep.episode, robot_type=ep.info.get('robot_type'),
        codebase_version=ep.info.get('codebase_version'),
        files={str(p.relative_to(ep.root)): dict(bytes=p.stat().st_size, sha256=sha256(p))
               for p in (ep.rgb_path, ep.depth_path, ep.root / 'meta/info.json',
                         ep.root / 'meta/episodes.jsonl')},
        rgb=dict(codec=ep.rgb_track.codec, width=ep.rgb_track.width, height=ep.rgb_track.height,
                 frames=len(rgb_pts), info_video=feat[RGB_KEY]['video_info']),
        depth=dict(codec=ep.depth_track.codec, width=ep.depth_track.width, height=ep.depth_track.height,
                   frames=len(depth_pts), info_video=feat[DEPTH_KEY]['video_info'],
                   sample_format='one 16-bit grayscale PNG per MP4 sample',
                   unit='millimetre (inferred: table at ~0.76 m, see README)',
                   invalid_values=list(DEPTH_INVALID),
                   zero_fraction=stats['zero'] / stats['px'], saturated_65535_fraction=stats['sat'] / stats['px'],
                   valid_mm_percentiles={str(p): float(np.percentile(values, p)) for p in (1, 5, 50, 95, 99)},
                   sampled_every_n_frames=stat_every),
        timestamps=dict(fps_info=ep.info.get('fps'), rgb_first_last_s=[float(rgb_pts[0]), float(rgb_pts[-1])],
                        max_abs_rgb_minus_depth_s=float(np.abs(rgb_pts[:n] - depth_pts[:n]).max()),
                        rgb_dt_s=[float(np.diff(rgb_pts).min()), float(np.diff(rgb_pts).max())],
                        note='container presentation times only; capture-time sync is not published'),
        intrinsics=dict(rgb=ep.cam_rgb, depth=ep.cam_depth,
                        same_serial=ep.cam_rgb.get('SN') == ep.cam_depth.get('SN')),
        registration=dict(model='depth camera = RGB camera shifted by baseline along x; no rotation',
                          extrinsics_published=False, fitted_baseline_m=best,
                          edge_distance_px={'unregistered_b0': scores.get(0.0), 'fitted': scores[best]},
                          fit_frames=list(fit_frames), scores=scores),
        issues=issues)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')
    return report


def make_sample(root, episode, frame, baseline_m, out, box=None):
    ep = Episode(root, episode)
    (_, t_rgb, t_depth, rgb, raw), = list(ep.frames([frame]))
    K = ep.K_rgb.copy()
    rgb_u = cv2.undistort(rgb, ep.K_rgb, ep.dist_rgb)  # pinhole image for F2G, same K
    depth = register_depth(raw, ep.K_depth, K, baseline_m, rgb.shape[:2], dist_rgb=None)
    if box is None:
        box, box_meta = vlm_box(ep.info, ep.episode, frame, rgb.shape[:2])
    else:
        box_meta = dict(source='user-supplied box')
    mask, plane = demo_mask(depth, K, box)
    sel = mask > 0
    checks = dict(
        frame=frame, t_rgb_s=t_rgb, t_depth_s=t_depth, mask_pixels=int(sel.sum()),
        mask_valid_depth_fraction=float((depth[sel] > 0).mean()),
        object_median_depth_m=float(np.median(depth[sel & (depth > 0)])),
        depth_valid_fraction=float((depth > 0).mean()),
        edge_distance_px=edge_distance(rgb_u, depth),
        edge_distance_unregistered_px=edge_distance(rgb_u, register_depth(raw, ep.K_depth, K, 0.0, dist_rgb=None)))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / 'rgb.png'), rgb_u[:, :, ::-1])
    np.save(out / 'depth.npy', depth.astype(np.float32))
    cv2.imwrite(str(out / 'mask.png'), mask)
    np.savetxt(out / 'K.txt', K.astype(np.float32))
    (out / 'input.json').write_text(json.dumps(dict(
        sample=dict(dataset='AgiBotWorld2026', root=str(root), episode=ep.episode, frame=frame,
                    target=box_meta.get('target')),
        depth_scale=1.0, depth_unit='meters', channel_order='RGB', mask_values=[0, 255],
        alignment=f'depth reprojected into the undistorted RGB camera with a fitted x baseline '
                  f'of {baseline_m} m (no published extrinsics)',
        mask_source='AUTOMATIC DEMO MASK, not ground truth: VLM bbox + pixels above the fitted '
                    'supporting plane', ground_truth_pose=None), indent=2) + '\n')
    (out / 'checks.json').write_text(json.dumps(dict(
        schema=SCHEMA, checks=checks, box_xyxy_px=[float(c) for c in box], box=box_meta, plane=plane,
        K_rgb=ep.K_rgb.tolist(), dist_rgb_removed=ep.dist_rgb.tolist(), K_depth=ep.K_depth.tolist(),
        baseline_m=baseline_m,
        source={str(p.relative_to(ep.root)): sha256(p) for p in (ep.rgb_path, ep.depth_path)}),
        indent=2) + '\n')
    lines = [f'{sha256(p)}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name != 'SHA256SUMS']
    (out / 'SHA256SUMS').write_text(''.join(lines))
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('audit')
    a.add_argument('--root', required=True, help='task folder containing meta/, data/, videos/')
    a.add_argument('--episode', type=int, default=0)
    a.add_argument('--out', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--root', required=True)
    s.add_argument('--episode', type=int, default=0)
    s.add_argument('--frame', type=int, required=True)
    s.add_argument('--baseline', type=float, required=True, help='metres; from the audit fit')
    s.add_argument('--box', type=float, nargs=4, help='x0 y0 x1 y1 px; default: VLM bbox at frame')
    s.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'audit':
            r = audit(args.root, args.episode, args.out)
            print(json.dumps(dict(depth=r['depth']['valid_mm_percentiles'], registration=r['registration']['edge_distance_px'],
                                  baseline_m=r['registration']['fitted_baseline_m'], issues=r['issues']), indent=2))
        else:
            print(json.dumps(make_sample(args.root, args.episode, args.frame, args.baseline, args.out, args.box), indent=2))
    except (ValueError, KeyError) as exc:
        print(f'error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
