"""Download COCO val and a disjoint, deterministic train calibration subset."""
import concurrent.futures
import json
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

from .common import ROOT, digest, write_json

WEIGHT_SHA = '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
BUCKET = 'https://s3.amazonaws.com/images.cocodataset.org'


def download(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        return
    part = path.with_suffix(path.suffix + '.part')
    # A failed download stays .part; restart it cleanly next time.
    subprocess.run(['curl', '-fL', '--retry', '3', '--connect-timeout', '30',
                    '--silent', '--show-error', url, '-o', str(part)], check=True)
    if not part.stat().st_size:
        raise ValueError(f'Empty download: {url}')
    part.replace(path)


def safe_member(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe archive member: {name}')
    return p


def extract(path, target, names=None):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError(f'ZIP CRC check failed: {path}. Move the bad file aside and retry.')
        chosen = names or z.namelist()
        for name in chosen:
            safe_member(name)
            z.extract(name, target)


def prepare(custom_calibration=None):
    from PIL import Image
    import yaml
    root = ROOT / 'data/coco'
    cache = ROOT / 'data/downloads'
    root.mkdir(parents=True, exist_ok=True)
    weight = ROOT / 'models/weights/yolo11n.pt'
    print('Preparing YOLO11n checkpoint and COCO data...', flush=True)
    download('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt', weight)
    if digest(weight) != WEIGHT_SHA:
        raise ValueError('YOLO11n checkpoint hash differs from the laptop reference; do not silently substitute weights.')
    annotation_zip = cache / 'annotations_trainval2017.zip'
    if not (root/'annotations/instances_val2017.json').is_file() or (
            custom_calibration is None and not (root/'annotations/instances_train2017.json').is_file()):
        print('Downloading/checking COCO annotations (~250 MB)...', flush=True)
        download(BUCKET + '/annotations/annotations_trainval2017.zip', annotation_zip)
        extract(annotation_zip, root, ['annotations/instances_val2017.json',
                                      'annotations/instances_train2017.json'])
    gt = json.loads((root/'annotations/instances_val2017.json').read_text())
    assert len(gt['images']) == 5000
    val_images = [root/'val2017'/x['file_name'] for x in gt['images']]
    if not all(p.is_file() for p in val_images):
        print('Downloading/checking COCO val2017 (~0.8 GB)...', flush=True)
        archive = cache / 'val2017.zip'
        download(BUCKET + '/zips/val2017.zip', archive)
        extract(archive, root)
    for p in val_images:
        if not p.is_file():
            raise FileNotFoundError(p)
    names = {i: c['name'] for i, c in enumerate(sorted(gt['categories'], key=lambda x: x['id']))}
    records = []
    if custom_calibration:
        source = Path(custom_calibration).resolve(strict=True)
        selected = sorted(p for p in source.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        if len(selected) != 512:
            raise ValueError(f'Expected exactly 512 calibration images, got {len(selected)} in {source}')
        val_hashes = {digest(p) for p in val_images}
        for p in selected:
            checksum = digest(p)
            if checksum in val_hashes:
                raise ValueError(f'Calibration image duplicates a validation image: {p}')
            records.append({'path': str(p), 'sha256': checksum})
        calibration_source = 'custom-512; compare manifest with laptop before claiming matched calibration'
    else:
        train = json.loads((root/'annotations/instances_train2017.json').read_text())
        chosen = sorted(train['images'], key=lambda x: x['id'])[:512]
        assert not {x['id'] for x in chosen} & {x['id'] for x in gt['images']}
        selected = [ROOT/'data/calibration/train2017'/x['file_name'] for x in chosen]
        print('Preparing 512 COCO train2017 calibration images (not validation images)...', flush=True)
        def one(pair):
            entry, path = pair
            url = BUCKET + '/train2017/' + entry['file_name']
            download(url, path)
            with Image.open(path) as img:
                img.verify()
            return {'path': str(path), 'image_id': entry['id'], 'url': url, 'sha256': digest(path)}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            records = list(pool.map(one, zip(chosen, selected)))
        calibration_source = 'COCO train2017 first 512 sorted image IDs; differs from laptop AgiBot calibration'
    calibration = ROOT/'data/calibration'
    calibration.mkdir(parents=True, exist_ok=True)
    # Absolute list paths are generated on this machine, never committed.
    (calibration/'images.txt').write_text(''.join(str(p)+'\n' for p in selected), encoding='utf-8')
    (calibration/'calibration.yaml').write_text(yaml.safe_dump({
        'path': str(calibration), 'train': 'images.txt', 'val': 'images.txt', 'names': names,
    }, sort_keys=False), encoding='utf-8')
    manifest = {'calibration_source': calibration_source, 'calibration_images': records,
                'weights_sha256': digest(weight), 'val_annotations_sha256': digest(root/'annotations/instances_val2017.json'),
                'val_images': [{'name': p.name, 'sha256': digest(p)} for p in sorted(val_images)]}
    write_json(ROOT/'data/manifest.json', manifest)
    print('COCO ready: 5,000 validation images; calibration ready: 512 separate images.', flush=True)
    return manifest
