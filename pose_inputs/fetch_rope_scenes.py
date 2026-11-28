"""Download a few ROPE scenes (meta, color, depth, mask) from the official Omni6DPose links.

    python3 pose_inputs/fetch_rope_scenes.py --scenes 000000 000241 --out data/rope

Layout produced: <out>/ROPE/<scene>/<frame>_{color.png,depth.exr,mask.exr,meta.json}
Zips are kept in <out>/downloads/ with their SHA-256 in <out>/downloads/SHA256SUMS.
Upstream publishes no checksums, so these hashes record provenance, not authenticity.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

LINKS = 'https://raw.githubusercontent.com/Omni6DPose/Omni6DPoseAPI/main/data_links.json'
TYPES = ('meta', 'color', 'depth', 'mask')  # mask_sam is not needed by F2G


def direct(url):
    return url.replace('dl=0', 'dl=1')


def fetch(url, dest):
    # curl uses the system certificate store; python.org builds may lack one.
    tmp = dest.with_suffix(dest.suffix + '.part')
    subprocess.run(['curl', '-fsSL', '--retry', '3', '-o', str(tmp), direct(url)], check=True)
    tmp.rename(dest)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def safe_extract(zpath, scene_dir):
    """Extract only plain files, flattened into scene_dir; refuse absolute or '..' paths."""
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f'{zpath.name}: CRC error in {bad}')
        for info in z.infolist():
            name = PurePosixPath(info.filename)
            if info.is_dir() or name.name.startswith('.') or '__MACOSX' in name.parts:
                continue
            if name.is_absolute() or '..' in name.parts:
                raise ValueError(f'{zpath.name}: unsafe path {info.filename}')
            with z.open(info) as src, open(scene_dir / name.name, 'wb') as dst:
                shutil.copyfileobj(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenes', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    dl = out / 'downloads'
    dl.mkdir(parents=True, exist_ok=True)
    links_file = dl / 'data_links.json'
    fetch(LINKS, links_file)
    links = json.loads(links_file.read_text())['ROPE']
    sums = []
    for scene in a.scenes:
        scene_dir = out / 'ROPE' / scene
        scene_dir.mkdir(parents=True, exist_ok=True)
        for t in TYPES:
            key = f'{scene}-{t}.zip'
            if key not in links:
                sys.exit(f'error: {key} not in {LINKS}')
            z = dl / key
            if not z.exists():
                print(f'downloading {key}', flush=True)
                fetch(links[key], z)
            if not zipfile.is_zipfile(z):
                sys.exit(f'error: {z} is not a ZIP (Dropbox may have returned an HTML page)')
            safe_extract(z, scene_dir)
            sums.append(f'{sha256(z)}  {key}\n')
        n = len(list(scene_dir.glob('*_color.png')))
        # The scene is complete again, so frame sampling is valid: drop the prune marker.
        (scene_dir / 'PRUNED.json').unlink(missing_ok=True)
        print(f'{scene}: {n} frames')
    (dl / 'SHA256SUMS').write_text(''.join(sums))


if __name__ == '__main__':
    main()
