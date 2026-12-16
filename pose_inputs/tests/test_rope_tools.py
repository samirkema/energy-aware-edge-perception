"""CPU tests for rope_tools. Run: python3 -m pytest pose_inputs/tests -q"""
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')

import cv2
import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rope_tools as rt  # noqa: E402

EXAMPLE = HERE.parents[1] / 'models/F2G-Pose/examples/rope'
FRAME = '000157/000800_'
TEAPOT = ('real-teapot_002', 1)


@pytest.fixture
def rope(tmp_path):
    """A private copy of the bundled ROPE frame that each test may corrupt."""
    if not (EXAMPLE / 'raw').exists():
        pytest.skip('needs the example data of F2G-Pose: git clone https://github.com/jrryzh/F2G-Pose models/F2G-Pose')
    shutil.copytree(EXAMPLE / 'raw', tmp_path / 'raw')
    return tmp_path / 'raw/ROPE', tmp_path / 'raw/Meta/real_obj_meta.json'


def rewrite_exr(path, fn):
    a = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    assert cv2.imwrite(str(path), fn(a).astype(np.float32))


def test_sample_reproduces_upstream_example(rope, tmp_path):
    root, _ = rope
    rec, checks = rt.make_sample(root, FRAME, *TEAPOT, tmp_path / 'out')
    out = tmp_path / 'out'
    assert checks['passed']
    for name in ('depth.npy', 'K.txt', 'input.json', 'sample_manifest.jsonl'):
        assert (out / name).read_bytes() == (EXAMPLE / name).read_bytes(), name
    for name in ('rgb.png', 'mask.png'):  # PNG bytes vary with Pillow; pixels must not
        assert np.array_equal(np.asarray(Image.open(out / name)),
                              np.asarray(Image.open(EXAMPLE / name))), name
    depth = np.load(out / 'depth.npy')
    assert depth.dtype == np.float32 and 0.5 < checks['object_median_depth_m'] < 1.0
    assert set(np.unique(np.asarray(Image.open(out / 'mask.png')))) == {0, 255}
    assert rt.verify(out) == []


def test_subset_accounts_for_every_object(rope, tmp_path):
    root, meta = rope
    info = rt.build_subset(root, meta, tmp_path / 's', every=1)
    lines = (tmp_path / 's/sample_manifest.jsonl').read_text().splitlines()
    assert info['counts'] == dict(sequences=1, frames=1, objects=4, excluded=0,
                                  flagged_failures=0, with_warnings=0)
    assert [json.loads(l)['mask_id'] for l in lines] == [1, 2, 3, 4]
    gt = [json.loads(l) for l in (tmp_path / 's/gt.jsonl').read_text().splitlines()]
    assert all(len(g['quaternion_wxyz']) == 4 and len(g['translation_m']) == 3 for g in gt)
    assert info['is_full_test'] is False


def test_subset_is_deterministic(rope, tmp_path):
    root, meta = rope
    a = rt.build_subset(root, meta, tmp_path / 'a', every=1)
    b = rt.build_subset(root, meta, tmp_path / 'b', every=1)
    assert a['manifest_sha256'] == b['manifest_sha256']


def test_missing_file_is_recorded_not_skipped(rope, tmp_path):
    root, meta = rope
    (root / f'{FRAME}depth.exr').unlink()
    with pytest.raises(rt.SampleError, match='missing'):
        rt.make_sample(root, FRAME, *TEAPOT, tmp_path / 'out')
    info = rt.build_subset(root, meta, tmp_path / 's', every=1)
    excluded = (tmp_path / 's/excluded.jsonl').read_text()
    assert info['counts']['excluded'] == 1 and 'missing' in excluded


def test_truncated_exr_is_rejected(rope, tmp_path):
    root, _ = rope
    p = root / f'{FRAME}depth.exr'
    p.write_bytes(p.read_bytes()[:1000])
    with pytest.raises(rt.SampleError):
        rt.make_sample(root, FRAME, *TEAPOT, tmp_path / 'out')


def test_wrong_mask_id_is_rejected(rope, tmp_path):
    root, _ = rope
    with pytest.raises(rt.SampleError, match='not in frame metadata'):
        rt.make_sample(root, FRAME, 'real-teapot_002', 9, tmp_path / 'out')


def test_millimetre_depth_fails_unit_check(rope, tmp_path):
    root, _ = rope
    rewrite_exr(root / f'{FRAME}depth.exr', lambda d: d * 1000)
    with pytest.raises(rt.SampleError, match='units or alignment'):
        rt.make_sample(root, FRAME, *TEAPOT, tmp_path / 'out')


def test_shifted_mask_fails_alignment_check(rope, tmp_path):
    root, _ = rope
    rewrite_exr(root / f'{FRAME}mask.exr', lambda m: np.roll(m, 200, axis=1))
    with pytest.raises(rt.SampleError, match='misaligned|units or alignment'):
        rt.make_sample(root, FRAME, *TEAPOT, tmp_path / 'out')


def test_intrinsics_aspect_mismatch(rope, tmp_path):
    root, _ = rope
    p = root / f'{FRAME}meta.json'
    m = json.loads(p.read_text())
    m['camera']['intrinsics']['width'] *= 2
    p.write_text(json.dumps(m))
    with pytest.raises(rt.SampleError, match='aspect'):
        rt.make_sample(root, FRAME, *TEAPOT, tmp_path / 'out')


def test_object_absent_from_object_meta_is_excluded(rope, tmp_path):
    root, meta = rope
    m = json.loads(meta.read_text())
    del m['instance_dict']['real-mango_003']
    meta.write_text(json.dumps(m))
    info = rt.build_subset(root, meta, tmp_path / 's', every=1)
    assert info['counts']['objects'] == 3 and info['counts']['excluded'] == 1
    assert 'object absent' in (tmp_path / 's/excluded.jsonl').read_text()


def test_verify_detects_modified_file(rope, tmp_path):
    root, _ = rope
    rt.make_sample(root, FRAME, *TEAPOT, tmp_path / 'out')
    (tmp_path / 'out/K.txt').write_text('tampered')
    assert rt.verify(tmp_path / 'out') == ['K.txt']


def test_prune_keeps_manifest_frames_and_blocks_resampling(rope, tmp_path):
    root, meta = rope
    seq = root / '000157'
    for name in ('000850_color.png', '000850_meta.json'):  # an extra, unused frame
        (seq / name).write_bytes(b'x')
    manifest = tmp_path / 'm.jsonl'
    manifest.write_text(rt.manifest_text([dict(frame=FRAME, object_id='real-teapot_002', mask_id=1,
                                               class_label=130, class_name='teapot')]))
    report = rt.prune(root, manifest)
    assert report['000157'] == dict(frames_before=2, frames_kept=1, files_deleted=2)
    assert not (seq / '000850_color.png').exists() and (seq / f'000800_color.png').exists()
    assert (seq / rt.PRUNED).exists()
    with pytest.raises(rt.SampleError, match='pruned'):
        rt.build_subset(root, meta, tmp_path / 's', every=50)
    info = rt.build_subset(root, meta, tmp_path / 's', every=1)  # rebuilding from kept frames is fine
    assert info['counts']['objects'] == 4


def test_prune_refuses_when_manifest_frame_is_missing(rope, tmp_path):
    root, _ = rope
    manifest = tmp_path / 'm.jsonl'
    manifest.write_text(rt.manifest_text([dict(frame='000157/000999_', object_id='x', mask_id=1,
                                               class_label=0, class_name='x')]))
    with pytest.raises(rt.SampleError, match='nothing deleted'):
        rt.prune(root, manifest)
    assert (root / f'{FRAME}color.png').exists()
