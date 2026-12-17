"""Original subset accuracy through the upstream evaluator (no timing claim).

--precision bf16 (original variant only) uses the upstream autocast path, the precision of the
authors' historical evaluation; FP32 stays the default.
"""
from argparse import ArgumentParser, Namespace
import hashlib
import json
from pathlib import Path
import shutil
from contextlib import ExitStack


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=('original', 'moe', 'both'), default='original')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--radio-reference', type=Path, help='Successful FP32 four-way run with the existing local engine')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32')
    args = parser.parse_args()
    if args.precision != 'fp32' and args.variant != 'original':
        parser.error('--precision bf16 is supported for the original variant only')
    if args.variant != 'original' and args.baseline is None:
        parser.error('--baseline is required for optimized comparisons')
    if args.variant == 'both' and args.radio_reference is None:
        parser.error('--radio-reference is required for the combined variant')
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
        precision=args.precision, data_root=str(data), object_meta=str(meta),
        workers=0, batch_size=1, limit=None, split='rope', protocol='full',
        metric_workers=1, manifest=str(manifest), metadata_exclusions=None,
        shard_count=1, shard_index=0,
    )
    provenance = dict(variant=args.variant, arguments=vars(config), torch=torch.__version__,
                      cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                      tf32=False, precision=args.precision, manifest_sha256=digest(manifest),
                      checkpoint_sha256=digest(Path(config.checkpoint)),
                      radio_checkpoint_sha256=digest(Path(config.radio_checkpoint)),
                      source_sha256={str(p.relative_to(source)): digest(p) for p in source.rglob('*.py')},
                      timing_status='NOT_A_TIMING_BENCHMARK: official subset accuracy only')
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    if args.variant in ('moe', 'both'):
        from f2g_accuracy_moe import check_reference, patched_estimator
        from f2g_moe_batched import BatchedMoeContext
        import f2g_pose.estimator as estimator_module
        from f2g_pose.transformer import MoeMlp
        check_reference(args.baseline, provenance)
        for name in ('f2g_accuracy_moe.py', 'f2g_moe_batched.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
    radio_config = None
    if args.variant == 'both':
        from f2g_accuracy_radio import checked_engine, patched_radio_estimator
        print('Verifying the existing FP32 RADIO engine and its reference checks...', flush=True)
        engine, radio_config = checked_engine(args.radio_reference.resolve(), root, provenance, torch)
        (output / 'radio_engine.json').write_text(json.dumps(radio_config, indent=2) + '\n')
        for name in ('f2g_accuracy_radio.py', 'f2g_radio_trt.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
    radio_mode = 'TensorRT RADIO FP32' if args.variant == 'both' else 'PyTorch RADIO'
    print(f'Running {args.variant} {args.precision.upper()} accuracy; batch 1, seed 0, {radio_mode}.', flush=True)
    audit, radio_audit = None, None
    with ExitStack() as contexts:
        if radio_config is not None:
            radio_audit = contexts.enter_context(patched_radio_estimator(
                estimator_module, engine, radio_config['identity']['image_size'], torch))
        if args.variant in ('moe', 'both'):
            audit = contexts.enter_context(patched_estimator(estimator_module, MoeMlp, BatchedMoeContext))
        try:
            evaluate(config)
        finally:
            if audit is not None:
                (output / 'moe_adapter.json').write_text(json.dumps(audit, indent=2) + '\n')
            if radio_audit is not None:
                (output / 'radio_adapter.json').write_text(json.dumps(radio_audit, indent=2) + '\n')
    if audit is not None and (audit['estimators'] != 1 or not audit['calls']
                              or any(count != 186 for count in audit['calls'].values())):
        raise RuntimeError('MoE adapter execution count differs from expected 186 calls per module')
    if radio_audit is not None and (radio_audit['estimators'] != 1 or radio_audit['calls'] != 186):
        raise RuntimeError('RADIO adapter execution count differs from expected 186 calls')
    metrics = json.loads((output / 'evaluation/metrics.json').read_text())
    print('Evaluated objects:', metrics['sample_count'], 'Excluded:', metrics['excluded_count'])
    print(args.variant, 'AUC50 (%):', 100 * metrics['class_means']['iou_auc'][1])
    if metrics['sample_count'] != 186 or metrics['excluded_count'] != 0:
        raise RuntimeError('Subset accounting differs from 186 evaluated objects / zero exclusions; inspect saved metrics')
    if args.variant == 'moe':
        from f2g_accuracy_moe import compare_saved
        comparison = compare_saved(args.baseline / 'evaluation', output / 'evaluation')
        (output / 'accuracy_comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
        print(json.dumps(comparison, indent=2))
        if not comparison['strict_passed']:
            raise RuntimeError('Strict pose/size comparison failed; saved metrics remain available for investigation')
    elif args.variant == 'both':
        from f2g_accuracy_radio import compare_combined
        comparison = compare_combined(args.baseline / 'evaluation', output / 'evaluation')
        (output / 'accuracy_comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
        print(json.dumps(comparison, indent=2))
    print('Accuracy run complete. Runtime is not a validated performance measurement.')


if __name__ == '__main__':
    main()
