"""Check real same-frame batching before building a batch-capable RADIO engine.

No timing, energy or new AUC claim. RADIO stays PyTorch for both variants.
All outputs are pose/size only, matching the official subset accuracy protocol.
"""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
from f2g_frame_batches import frame_batches, occupancy, decode_arrays, strict_comparison
from f2g_accuracy_moe import check_reference


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def validate_inputs(root, baseline, combined, output, torch):
    provenance = json.loads((baseline / 'provenance.json').read_text())
    current = dict(provenance)
    args = dict(provenance['arguments'])
    repo = root / 'energy-aware-edge-perception'
    subset = repo / 'pose_inputs/artifacts/rope/subset_2scenes'
    data = repo / 'data/rope/ROPE'
    meta = root / 'examples/rope/raw/Meta/real_obj_meta.json'
    manifest = subset / 'sample_manifest.jsonl'
    info = json.loads((subset / 'subset_info.json').read_text())
    paths = {data / name: sha for name, sha in info['source_files_sha256'].items()}
    paths.update({manifest: info['manifest_sha256'], meta: info['object_meta_sha256']})
    for path, expected in paths.items():
        if not path.is_file() or digest(path) != expected:
            raise ValueError('Changed or missing subset file: ' + str(path))
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    if len(records) != 186 or len({r['frame'] for r in records}) != 37:
        raise ValueError('Expected the fixed 37-frame / 186-object subset')
    if records != [json.loads(line) for line in (baseline / 'evaluation/sample_manifest.jsonl').read_text().splitlines()]:
        raise ValueError('Baseline object identity/order differs')
    source = root / 'src/f2g_pose'
    import f2g_pose
    if not Path(f2g_pose.__file__).resolve().is_relative_to(source.resolve()):
        raise ValueError('Imported F2G checkout differs')
    args.update(checkpoint=str(root / 'weights/f2g-pose.pt'),
                radio_repository=str(root / 'third_party_local/RADIO'),
                radio_checkpoint=str(root / 'weights/radio-v2.5-l_half.pth.tar'),
                manifest=str(manifest), data_root=str(data), object_meta=str(meta), output=str(output))
    current.update(arguments=args, torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0), tf32=False, manifest_sha256=digest(manifest),
                   checkpoint_sha256=digest(args['checkpoint']), radio_checkpoint_sha256=digest(args['radio_checkpoint']),
                   source_sha256={str(p.relative_to(source)): digest(p) for p in source.rglob('*.py')})
    check_reference(baseline, current)
    if (combined / 'exit_code.txt').read_text().strip() != '0':
        raise ValueError('Combined accuracy reference did not finish')
    check_reference(baseline, json.loads((combined / 'provenance.json').read_text()))
    # The combined reference records the RADIO source identity; the original
    # evaluator's provenance records only F2G source, so verify both explicitly.
    identity = json.loads((combined / 'radio_engine.json').read_text())['identity']
    tree = hashlib.sha256()
    radio = Path(args['radio_repository'])
    for path in sorted(radio.rglob('*.py')):
        tree.update(str(path.relative_to(radio)).encode())
        tree.update(bytes.fromhex(digest(path)))
    if tree.hexdigest() != identity['radio_source_sha256']:
        raise ValueError('RADIO source differs from the validated combined reference')
    current.update(variant='batch_preflight', capacities=[1, 2, 4, 8, 16],
                   radio='PyTorch FP32 for original and MoE variants; no TensorRT engine loaded',
                   return_shape=False, energy=None, timing_status='NOT_A_TIMING_BENCHMARK',
                   reference=str(baseline), combined_reference=str(combined),
                   radio_source_sha256=tree.hexdigest(),
                   frame_policy='Same-frame chunks; no duplication or cross-frame filling; outputs restored to manifest order')
    write(output / 'provenance.json', current)
    shutil.copy2(manifest, output / 'sample_manifest.jsonl')
    return current, records


def predict_batches(estimator, items, batches, torch):
    from f2g_pose.geometry import compute_rotation_matrix_from_ortho6d
    arrays = dict(pred_affine=np.empty((len(items), 4, 4), np.float32),
                  pred_size=np.empty((len(items), 3), np.float32))
    with torch.inference_mode():
        for indices in batches:
            selected = [items[index] for index in indices]
            observations = [item['observation'] for item in selected]
            inputs = [torch.from_numpy(np.stack([getattr(obs, key) for obs in observations])).to(estimator.device)
                      for key in ('points', 'rgb', 'rows', 'columns')]
            ret = estimator.model(*inputs, return_shape=False)
            decoded = decode_arrays(compute_rotation_matrix_from_ortho6d(ret[2].float()).cpu().numpy(),
                                    ret[3].float().cpu().numpy(), ret[4].float().cpu().numpy(),
                                    np.stack([obs.center for obs in observations]))
            for key in arrays:
                arrays[key][indices] = decoded[key]
            # Do not retain the previous batch's GPU outputs during the next call.
            del inputs, ret, decoded
    torch.cuda.synchronize(estimator.device)
    return arrays


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', passes={}, failures=[], energy=None,
                   scope='Batch compatibility and strict pose/size checks only; no timing, energy or new AUC measurement')
    torch = None
    try:
        for name in (Path(__file__).name, 'f2g_frame_batches.py', 'f2g_moe_batched.py', 'f2g_accuracy_moe.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)
        provenance, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        plans = {b: frame_batches(records, b) for b in provenance['capacities']}
        write(output / 'batch_plan.json', {b: dict(**occupancy(records, b), manifest_indices=plan) for b, plan in plans.items()})
        summary['frame_object_counts'] = dict(Counter(Counter(r['frame'] for r in records).values()))
        print('Verified 186 objects / 37 frames. Maximum real batch:', max(map(len, plans[16])), flush=True)
        print('Loading original model. RADIO remains PyTorch; no engine build.', flush=True)
        from f2g_pose.estimator import PoseEstimator
        from f2g_pose.data import PoseDataset
        from f2g_pose.transformer import MoeMlp
        from f2g_moe_batched import BatchedMoeContext
        config = provenance['arguments']
        estimator = PoseEstimator(config['checkpoint'], radio_repository=config['radio_repository'],
                                  radio_checkpoint=config['radio_checkpoint'], device='cuda:0', seed=0)
        dataset = PoseDataset(config['data_root'], records, seed=0, image_size=estimator.config['image_size'])
        print('Preparing fixed CPU observations once for all comparisons...', flush=True)
        items = [dataset[index] for index in range(len(records))]
        errors = [item for item in items if 'error' in item]
        if errors:
            write(output / 'invalid_objects.json', errors)
            raise ValueError('Invalid observations; no objects are silently excluded')
        observations_hash = hashlib.sha256()
        for item in items:
            for key in ('points', 'rgb', 'rows', 'columns', 'center'):
                array = np.ascontiguousarray(getattr(item['observation'], key))
                observations_hash.update(str((key, array.shape, array.dtype.str)).encode())
                observations_hash.update(array.tobytes())
        summary['observations_sha256'] = observations_hash.hexdigest()
        keys = ('pred_affine', 'pred_size', 'gt_affine', 'gt_size', 'labels')
        saved_parts = {key: [] for key in keys}
        for path in sorted((args.baseline / 'evaluation/parts').glob('*.npz')):
            with np.load(path, allow_pickle=False) as part:
                for key in keys:
                    saved_parts[key].append(part[key])
        saved = {key: np.concatenate(value) for key, value in saved_parts.items()}
        for key, actual in (('gt_affine', np.stack([i['gt_affine'] for i in items])),
                            ('gt_size', np.stack([i['gt_size'] for i in items])),
                            ('labels', np.array([i['record']['class_label'] for i in items]))):
            if not np.array_equal(saved[key], actual):
                raise ValueError('Ground truth mismatch: ' + key)
        modules = [(name, module) for name, module in estimator.model.base_model.encoder.named_modules()
                   if isinstance(module, MoeMlp)]
        if len(modules) != 8:
            raise ValueError('Expected all eight MoE blocks')
        counts = dict.fromkeys((name for name, _ in modules), 0)
        handles = []
        def count(name):
            def hook(_module, _inputs):
                counts[name] += 1
            return hook
        for name, module in modules:
            handles.append(module.register_forward_pre_hook(count(name)))
        references = {}
        try:
            for variant in ('original', 'moe'):
                context = BatchedMoeContext(modules) if variant == 'moe' else nullcontext()
                with context as adapter:
                    if adapter is not None:
                        summary['packed_bytes'] = adapter.packed_bytes
                    for capacity, plan in plans.items():
                        label = f'{variant}-capacity-{capacity}'
                        summary['active_pass'] = label
                        write(output / 'summary.json', summary)
                        print(f'{label}: {len(plan)} calls, actual sizes {occupancy(records, capacity)["actual_batch_sizes"]}', flush=True)
                        before = dict(counts)
                        torch.cuda.reset_peak_memory_stats(estimator.device)
                        predictions = predict_batches(estimator, items, plan, torch)
                        audit = {name: counts[name] - before[name] for name in counts}
                        report = dict(**occupancy(records, capacity), module_calls=audit,
                                      peak_allocated_MiB=torch.cuda.max_memory_allocated(estimator.device) / 2**20,
                                      peak_reserved_MiB=torch.cuda.max_memory_reserved(estimator.device) / 2**20,
                                      memory_scope='Torch preflight peak only; no TensorRT or warmed latency measurement')
                        np.savez_compressed(output / (label + '.npz'), **predictions)
                        if any(value != len(plan) for value in audit.values()):
                            raise RuntimeError('MoE module call audit failed')
                        if capacity == 1:
                            references[variant] = predictions
                        reference = saved if variant == 'original' and capacity == 1 else references[variant]
                        report['vs_own_batch1'] = strict_comparison(reference, predictions)
                        report['vs_original_batch1'] = strict_comparison(references['original'], predictions)
                        report['passed'] = report['vs_own_batch1']['passed'] and report['vs_original_batch1']['passed']
                        summary['passes'][label] = report
                        if not report['passed']:
                            summary['failures'].append(label)
                        write(output / 'summary.json', summary)
                        print(label + ': ' + ('PASS' if report['passed'] else 'REVIEW (predictions saved)'), flush=True)
                        if variant == 'original' and capacity == 1 and not report['passed']:
                            raise AssertionError('Current batch-1 predictions do not reproduce the saved original reference')
        finally:
            for handle in handles:
                handle.remove()
        summary['status'] = 'PASS' if not summary['failures'] else 'REVIEW'
        summary.pop('active_pass', None)
        if summary['failures']:
            raise AssertionError('Batch strict checks failed; inspect saved predictions before timing')
        print('Batch preflight PASS. TensorRT batching and final ablation still require integration.', flush=True)
    except Exception as exc:
        summary.update(status='OOM' if torch is not None and isinstance(exc, torch.OutOfMemoryError) else 'REVIEW',
                       error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)


if __name__ == '__main__':
    main()
