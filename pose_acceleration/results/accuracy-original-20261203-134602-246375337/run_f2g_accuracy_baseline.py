"""Original FP32 subset accuracy through the upstream evaluator (no timing claim)."""
from argparse import ArgumentParser, Namespace
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    repo = root / 'energy-aware-edge-perception'
    subset = repo / 'pose_inputs/artifacts/rope/subset_2scenes'
    data = repo / 'data/rope/ROPE'
    meta = root / 'examples/rope/raw/Meta/real_obj_meta.json'
    manifest = subset / 'sample_manifest.jsonl'
    info = json.loads((subset / 'subset_info.json').read_text())
    expected = {data / name: value for name, value in info['source_files_sha256'].items()}
    expected.update({meta: info['object_meta_sha256'], manifest: info['manifest_sha256']})
    bad = [str(path) for path, value in expected.items() if not path.is_file() or digest(path) != value]
    if bad:
        raise RuntimeError('Missing or changed dataset files: ' + ', '.join(bad))
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if len(records) != 186 or len({r['frame'] for r in records}) != 37:
        raise RuntimeError('Expected the fixed 37-frame, 186-object subset')
    print('Verified dataset: 37 frames / 186 objects.', flush=True)

    # Export the installed checkout for inspecting the next MoE evaluator adapter.
    source = root / 'src/f2g_pose'
    shutil.copytree(source, output / 'upstream_source/f2g_pose',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'), dirs_exist_ok=False)
    shutil.copy2(__file__, output / Path(__file__).name)
    import torch
    import f2g_pose
    if not Path(f2g_pose.__file__).resolve().is_relative_to(source.resolve()):
        raise RuntimeError('The active environment imports F2G from a different checkout')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the active F2G environment')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from f2g_pose.evaluate import evaluate
    config = Namespace(
        checkpoint=str(root / 'weights/f2g-pose.pt'), config=None,
        radio_repository=str(root / 'third_party_local/RADIO'),
        radio_checkpoint=str(root / 'weights/radio-v2.5-l_half.pth.tar'),
        device='cuda:0', cache_dir=None, seed=0, output=str(output / 'evaluation'),
        precision='fp32', data_root=str(data), object_meta=str(meta),
        workers=0, batch_size=1, limit=None, split='rope', protocol='full',
        metric_workers=1, manifest=str(manifest), metadata_exclusions=None,
        shard_count=1, shard_index=0,
    )
    provenance = dict(variant='original', arguments=vars(config), torch=torch.__version__,
                      cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                      tf32=False, manifest_sha256=digest(manifest),
                      checkpoint_sha256=digest(Path(config.checkpoint)),
                      radio_checkpoint_sha256=digest(Path(config.radio_checkpoint)),
                      source_sha256={str(p.relative_to(source)): digest(p) for p in source.rglob('*.py')},
                      timing_status='NOT_VALIDATED: accuracy run only; WSL clock disagreement unresolved')
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print('Running original FP32 accuracy; batch 1, seed 0, no TensorRT or batched MoE.', flush=True)
    evaluate(config)
    metrics = json.loads((output / 'evaluation/metrics.json').read_text())
    print('Evaluated objects:', metrics['sample_count'], 'Excluded:', metrics['excluded_count'])
    print('Original AUC50 (%):', 100 * metrics['class_means']['iou_auc'][1])
    if metrics['sample_count'] != 186 or metrics['excluded_count'] != 0:
        raise RuntimeError('Subset accounting differs from 186 evaluated objects / zero exclusions; inspect saved metrics')
    print('Accuracy baseline complete. Runtime is not a validated performance measurement.')


if __name__ == '__main__':
    main()
