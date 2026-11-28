"""CPU tests for mp4_samples and agibot_tools (synthetic data; no AgiBot download needed)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agibot_tools as at  # noqa: E402
import mp4_samples  # noqa: E402

K = np.array([[300.0, 0, 32], [0, 300.0, 24], [0, 0, 1]])


def write_png_mp4(path, frames):
    """OpenCV stores PNG frames in MP4 under the 'mp4v' tag, like AgiBot's depth video."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'png '), 30, frames[0].shape[::-1], False)
    assert w.isOpened()
    for f in frames:
        w.write(f)
    w.release()


def test_mp4_samples_returns_exact_png_frames(tmp_path):
    frames = [np.full((48, 64), 40 * i, np.uint8) for i in range(3)]
    frames[1][10:20, 5:15] = 255
    write_png_mp4(tmp_path / 'v.mp4', frames)
    t = mp4_samples.video_track(tmp_path / 'v.mp4')
    assert len(t) == 3 and (t.width, t.height) == (64, 48)
    assert np.allclose(t.pts, [0, 1 / 30, 2 / 30])
    for i, f in enumerate(frames):
        data = t.sample(i)
        assert data.startswith(b'\x89PNG')
        assert np.array_equal(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED), f)


def test_mp4_samples_rejects_truncated_file(tmp_path):
    write_png_mp4(tmp_path / 'v.mp4', [np.zeros((48, 64), np.uint8)] * 3)
    data = (tmp_path / 'v.mp4').read_bytes()
    t = mp4_samples.video_track(tmp_path / 'v.mp4')
    (tmp_path / 'v.mp4').write_bytes(data[:t.offsets[2] + 5])  # cut inside the last sample
    with pytest.raises(ValueError, match='truncated'):
        t.sample(2)
    (tmp_path / 'w.mp4').write_bytes(b'\x00\x00\x00\x08free')
    with pytest.raises(ValueError, match='no moov'):
        mp4_samples.video_track(tmp_path / 'w.mp4')


def test_register_identity_and_invalid_values():
    raw = np.full((48, 64), 1000, np.uint16)
    raw[0, 0], raw[1, 1] = 0, 65535
    out = at.register_depth(raw, K, K, 0.0)
    assert out.dtype == np.float32
    assert out[5, 5] == pytest.approx(1.0) and out[0, 0] == 0 and out[1, 1] == 0


def test_register_baseline_shifts_by_disparity():
    raw = np.zeros((48, 64), np.uint16)
    raw[24, 32] = 1500  # 1.5 m
    out = at.register_depth(raw, K, K, -0.035)
    v, u = np.nonzero(out)
    assert (v[0], u[0]) == (24, 32 + round(300 * -0.035 / 1.5))  # 7 px to the left


def test_register_nearest_surface_wins():
    raw = np.zeros((48, 64), np.uint16)
    raw[24, 30], raw[24, 32] = 1000, 2000  # near (1 m) and far (2 m) points
    out = at.register_depth(raw, K, K, 0.0)
    assert out[24, 30] == pytest.approx(1.0) and out[24, 32] == pytest.approx(2.0)
    # Shift the near point by +2 px: it must overwrite the far one.
    out = at.register_depth(raw, K, K, 2 * 1.0 / 300)
    assert out[24, 32] == pytest.approx(1.0)


def test_demo_mask_finds_object_above_plane():
    h, w = 120, 160
    Kc = np.array([[200.0, 0, 80], [0, 200.0, 60], [0, 0, 1]])
    depth = np.full((h, w), 0.8, np.float32)  # flat table facing the camera
    depth[50:70, 60:100] = 0.75  # a 5 cm tall block
    mask, plane = at.demo_mask(depth, Kc, [55, 45, 105, 75])
    sel = mask > 0
    assert sel[50:70, 60:100].all() and sel.sum() == 20 * 40
    assert plane['plane_d_m'] == pytest.approx(0.8, abs=1e-3)


def test_demo_mask_errors_when_nothing_rises():
    depth = np.full((120, 160), 0.8, np.float32)
    with pytest.raises(ValueError, match='no pixel'):
        at.demo_mask(depth, np.array([[200.0, 0, 80], [0, 200.0, 60], [0, 0, 1]]), [55, 45, 105, 75])


def test_vlm_box_requires_annotation_at_frame():
    info = {'affordance_annotations': {'episodes': {'0': {'camera_key': 'observation.images.top_head',
            'segments': [{'instruction': 'x', 'frames': [{'frame_index': 5, 'modalities': {
                'bbox': {'found': True, 'target': 'box', 'bbox_xyxy_norm': [0.1, 0.2, 0.3, 0.4]}}}]}]}}}}
    box, meta = at.vlm_box(info, 0, 5, (400, 640))
    assert box == pytest.approx([64, 80, 192, 160]) and meta['target'] == 'box'
    with pytest.raises(ValueError, match='no VLM bbox'):
        at.vlm_box(info, 0, 6, (400, 640))
