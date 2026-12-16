"""Same-frame batching latency and throughput on the fixed 37-frame / 186-object subset.

Timed per frame, from RGB-D already in RAM to decoded pose/size for every object:
CPU preparation of all objects, then one model call per same-frame chunk
(upload, forward, rotation/translation/size decode, device-to-host copy).
Disk loading, model loading, engine deserialization and MoE weight packing are
outside timing. Outputs are pose/size only (return_shape=False), matching the
saved validation predictions used as correctness gates. No energy measurement.
"""
from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from f2g_batch_perf import (VARIANTS, configurations, distinct_capacities, round_schedule,
                            clock_agreement, summarize, summary_lines)
from f2g_frame_batches import frame_batches, occupancy, decode_arrays, strict_comparison
from run_f2g_batch_preflight import validate_inputs, write, digest

KEYS = ('points', 'rgb', 'rows', 'columns')
NUMERICAL_STATUS = {
    'original': 'PASS (batch preflight, strict rtol=1e-4/atol=1e-5)',
    'moe': 'PASS (batch preflight, strict rtol=1e-4/atol=1e-5)',
    'radio': 'REVIEW: new batch engine differs strictly on manifest indices 12/137; AUC50 not decreased (step 31)',
    'both': 'REVIEW: new batch engine differs strictly on manifest indices 12/137; AUC50 not decreased (step 31)',
    'both-b1': 'PASS (accepted batch-1 engine; combined AUC50 28.6857%)',
}


def raw_clock():
    try:
        return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    except (AttributeError, OSError):
        return None


def observation_hash(observations):
    h = hashlib.sha256()
    for obs in observations:
        for key in (*KEYS, 'center'):
            array = np.ascontiguousarray(getattr(obs, key))
            h.update(str((key, array.shape, array.dtype.str)).encode())
            h.update(array.tobytes())
    return h.hexdigest()


def preload(data_root, records, image_size, load_frame):
    """Read every frame once (untimed); keep exactly PoseDataset's per-object inputs."""
    frames, inputs = {}, []
    for record in records:
        if record['frame'] not in frames:
            frames[record['frame']] = load_frame(str(Path(data_root) / record['frame']))
        rgb, depth, mask, meta = frames[record['frame']]
        obj = next(o for o in meta.objects
                   if str(o.meta.oid) == record['object_id'] and o.mask_id == record['mask_id'])
        intr = meta.camera.intrinsics
        factor = rgb.shape[0] / intr.height
        if not np.isclose(rgb.shape[1] / intr.width, factor):
            raise ValueError('Dataset intrinsics/image aspect mismatch')
        K = np.array([[intr.fx * factor, 0, intr.cx * factor], [0, intr.fy * factor, intr.cy * factor], [0, 0, 1]],
                     np.float32)
        sid = f'0:{record["frame"]}:{record["object_id"]}:{record["mask_id"]}'
        seed = int.from_bytes(hashlib.sha256(sid.encode()).digest()[:8], 'little')
        inputs.append(dict(rgb=rgb, depth=depth, K=K, mask=(mask == obj.mask_id).astype(np.uint8),
                           seed=seed, image_size=image_size))
    return inputs


def frame_chunks(records, capacity):
    """Per frame, in manifest frame order: (frame, [manifest indices], [chunks])."""
    plan = frame_batches(records, capacity)
    frames = {}
    for chunk in plan:
        frames.setdefault(records[chunk[0]]['frame'], []).append(chunk)
    return [(frame, [i for c in chunks for i in c], chunks) for frame, chunks in frames.items()]


class FrameRunner:
    def __init__(self, estimator, inputs, prepare, ortho6d, torch):
        self.estimator, self.inputs, self.prepare, self.ortho6d, self.torch = estimator, inputs, prepare, ortho6d, torch

    def run(self, indices, chunks, predictions=None, observations=None):
        torch, device = self.torch, self.estimator.device
        t0 = time.perf_counter()
        obs = {}
        for i in indices:
            x = self.inputs[i]
            obs[i] = self.prepare(x['rgb'], x['depth'], x['K'], x['mask'], 1., seed=x['seed'],
                                  image_size=x['image_size'])
        t1 = time.perf_counter()
        events, completion = [], {}
        for chunk in chunks:
            selected = [obs[i] for i in chunk]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            tensors = [torch.from_numpy(np.stack([getattr(o, k) for o in selected])).to(device) for k in KEYS]
            ret = self.estimator.model(*tensors, return_shape=False)
            rotation = self.ortho6d(ret[2].float())
            translation, size = ret[3].float(), ret[4].float()
            end.record()
            decoded = decode_arrays(rotation.cpu().numpy(), translation.cpu().numpy(), size.cpu().numpy(),
                                    np.stack([o.center for o in selected]))
            done = time.perf_counter()
            events.append((start, end))
            for position, i in enumerate(chunk):
                completion[i] = (done - t0) * 1e3
                if predictions is not None:
                    for key in predictions:
                        predictions[key][i] = decoded[key][position]
            del tensors, ret, rotation, translation, size
        t2 = time.perf_counter()
        if observations is not None:
            observations.update(obs)
        cuda_ms = sum(s.elapsed_time(e) for s, e in events)
        return dict(frame_ms=(t2 - t0) * 1e3, prep_ms=(t1 - t0) * 1e3, gpu_host_ms=(t2 - t1) * 1e3,
                    cuda_ms=cuda_ms), completion


def reference_arrays(variant, capacity, preflight, batch_check):
    if variant == 'both-b1':
        path = preflight / 'original-capacity-1.npz'
    elif variant in ('original', 'moe'):
        path = preflight / f'{variant}-capacity-{capacity}.npz'
    else:
        path = batch_check / f'{variant}-capacity-{capacity}.npz'
    with np.load(path, allow_pickle=False) as archive:
        return str(path), {key: archive[key] for key in ('pred_affine', 'pred_size')}


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'radio-reference', 'preflight',
                 'batch-check', 'build-report', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--variants', nargs='+', default=['original', 'moe', 'both', 'both-b1'], choices=list(VARIANTS))
    parser.add_argument('--capacities', nargs='+', type=int, default=[1, 2, 4, 8])
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--sweeps', type=int, default=2, help='Measured passes over all 37 frames per configuration and round')
    parser.add_argument('--warmup-sweeps', type=int, default=1, help='Unrecorded sweeps; the first also checks predictions')
    args = parser.parse_args()
    if args.rounds < 1 or args.sweeps < 1 or args.warmup_sweeps < 1:
        parser.error('rounds, sweeps and warmup-sweeps must be >= 1')
    root, output = args.root.resolve(), args.output.resolve()
    preflight, batch_check = args.preflight.resolve(), args.batch_check.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', energy=None, issues=[],
                   scope='Same-frame batching latency/throughput; pose/size only; Torch memory excludes TensorRT; no energy')
    torch = None
    passes, frame_rows, object_rows, correctness = [], [], [], {}
    try:
        for name in (Path(__file__).name, 'f2g_batch_perf.py', 'f2g_frame_batches.py', 'f2g_moe_batched.py',
                     'f2g_radio_batch.py', 'f2g_radio_trt.py', 'run_f2g_batch_preflight.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        import tensorrt as trt
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        configs = configurations(args.variants, args.capacities)
        kept, aliases = distinct_capacities(records, sorted({c for _, c in configs}))
        configs = [(v, c) for v, c in configs if c in kept]
        plans = {c: frame_chunks(records, c) for c in kept}
        write(output / 'batch_plan.json', dict(
            measured={c: dict(**occupancy(records, c), manifest_indices=frame_batches(records, c)) for c in kept},
            identical_plan_aliases=aliases,
            frame_object_counts=dict(Counter(Counter(r['frame'] for r in records).values()))))
        expected_hash = json.loads((preflight / 'summary.json').read_text())['observations_sha256']
        check_summary = json.loads((batch_check / 'summary.json').read_text())
        if check_summary.get('observations_sha256') != expected_hash:
            raise ValueError('Batch-check and preflight observations differ')

        base = json.loads((args.combined_reference / 'radio_engine.json').read_text())['identity']
        engines = {}
        from build_f2g_radio_engine import check_runtime
        check_runtime(base, dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                                 capability=list(torch.cuda.get_device_capability(0))), trt.__version__)
        if {'radio', 'both'} & set(args.variants):
            from f2g_radio_batch import checked_batch_build
            engines['batch'], build = checked_batch_build(args.build_report, root, base)
            current['batch_engine'] = build
        if 'both-b1' in args.variants:
            from f2g_accuracy_radio import checked_engine
            engines['b1'], info = checked_engine(args.radio_reference.resolve(), root, current, torch)
            current['batch1_engine'] = info
        current.update(variant='frame_batching_performance', configurations=[list(c) for c in configs],
                       identical_plan_aliases=aliases, rounds=args.rounds, sweeps=args.sweeps,
                       warmup_sweeps=args.warmup_sweeps, return_shape=False, energy=None,
                       numerical_status={v: NUMERICAL_STATUS[v] for v in args.variants},
                       timing_scope='Per frame: CPU prepare of all objects + per-chunk upload/forward/decode/D2H; '
                                    'inputs preloaded in RAM; setup, engine load and weight packing excluded',
                       scripts_sha256={p.name: digest(p) for p in output.glob('*.py')})
        write(output / 'provenance.json', current)
        config = current['arguments']

        from f2g_pose.estimator import PoseEstimator
        from f2g_pose.data import load_frame
        from f2g_pose.preprocess import prepare
        from f2g_pose.geometry import compute_rotation_matrix_from_ortho6d
        from f2g_pose.transformer import MoeMlp
        from f2g_moe_batched import BatchedMoeContext
        from f2g_radio_trt import radio_context
        from f2g_radio_batch import batch_radio_context
        print('Loading F2G and preloading 37 frames into RAM (untimed)...', flush=True)
        estimator = PoseEstimator(config['checkpoint'], radio_repository=config['radio_repository'],
                                  radio_checkpoint=config['radio_checkpoint'], device='cuda:0', seed=0)
        image_size = estimator.config['image_size']
        if image_size != base['image_size']:
            raise ValueError('Model crop size differs from the engines')
        inputs = preload(config['data_root'], records, image_size, load_frame)
        runner = FrameRunner(estimator, inputs, prepare, compute_rotation_matrix_from_ortho6d, torch)
        radio = estimator.model.base_model.radio_encoder
        modules = [(n, m) for n, m in estimator.model.base_model.encoder.named_modules() if isinstance(m, MoeMlp)]
        if len(modules) != 8:
            raise ValueError('Expected eight MoE blocks')

        def contexts(variant):
            # Engine deserialization, RADIO offload and weight packing happen here, outside timing.
            stack = ExitStack()
            try:
                if variant in ('radio', 'both'):
                    stack.enter_context(batch_radio_context(radio, engines['batch'], estimator.device, image_size, torch))
                elif variant == 'both-b1':
                    stack.enter_context(radio_context(radio, engines['b1'], estimator.device, image_size, torch))
                if VARIANTS[variant][1] == 'batched':
                    stack.enter_context(BatchedMoeContext(modules))
            except BaseException:
                stack.close()
                raise
            return stack

        def sweep(capacity, check=None):
            rows, objs = [], []
            with torch.inference_mode():
                for frame_index, (frame, indices, chunks) in enumerate(plans[capacity]):
                    timing, completion = runner.run(indices, chunks, *(check or (None, None)))
                    rows.append(dict(frame_index=frame_index, frame=frame, objects=len(indices), calls=len(chunks),
                                     batch_sizes='+'.join(str(len(c)) for c in chunks), **timing))
                    objs.extend(dict(frame=frame, manifest_index=i, completion_ms=completion[i]) for i in indices)
            return rows, objs

        print(f'Configurations: {configs}; identical plans skipped: {aliases or "none"}', flush=True)
        for round_index in range(args.rounds):
            for variant, capacities in round_schedule(configs, round_index):
                with contexts(variant):
                    for capacity in capacities:
                        label = f'round-{round_index + 1}/{variant}/capacity-{capacity}'
                        summary['active_pass'] = label
                        write(output / 'summary.json', summary)
                        key = f'{variant}/capacity-{capacity}'
                        for w in range(args.warmup_sweeps):
                            if w == 0 and key not in correctness:
                                # First warmup sweep doubles as the correctness gate (untimed).
                                predictions = dict(pred_affine=np.empty((len(records), 4, 4), np.float32),
                                                   pred_size=np.empty((len(records), 3), np.float32))
                                observations = {}
                                counts = dict.fromkeys((n for n, _ in modules), 0)
                                hooks = [m.register_forward_pre_hook(
                                    lambda _m, _i, n=n: counts.__setitem__(n, counts[n] + 1)) for n, m in modules]
                                try:
                                    sweep(capacity, (predictions, observations))
                                finally:
                                    for hook in hooks:
                                        hook.remove()
                                obs_hash = observation_hash(observations[i] for i in range(len(records)))
                                path, reference = reference_arrays(variant, capacity, preflight, batch_check)
                                report = dict(reference=path, observations_sha256=obs_hash,
                                              observations_match_preflight=obs_hash == expected_hash,
                                              moe_calls=counts, planned_calls=sum(len(c) for _, _, c in plans[capacity]),
                                              comparison=strict_comparison(reference, predictions))
                                report['passed'] = (report['observations_match_preflight']
                                                    and report['comparison']['passed']
                                                    and all(v == report['planned_calls'] for v in counts.values()))
                                correctness[key] = report
                                np.savez_compressed(output / f'predictions-{variant}-capacity-{capacity}.npz', **predictions)
                                write(output / 'correctness.json', correctness)
                                print(f'{key}: reproduction check ' + ('PASS' if report['passed'] else 'FAIL'), flush=True)
                                if not report['passed']:
                                    raise AssertionError(f'{key} does not reproduce its saved validated predictions')
                            else:
                                sweep(capacity)
                        torch.cuda.synchronize(estimator.device)
                        torch.cuda.reset_peak_memory_stats(estimator.device)
                        perf0, utc0, raw0 = time.perf_counter(), time.time(), raw_clock()
                        rows, objs = [], []
                        for s in range(args.sweeps):
                            r, o = sweep(capacity)
                            rows += [dict(sweep=s, **x) for x in r]
                            objs += [dict(sweep=s, **x) for x in o]
                        perf1, utc1, raw1 = time.perf_counter(), time.time(), raw_clock()
                        free, total = torch.cuda.mem_get_info(estimator.device)
                        wall = perf1 - perf0
                        n_objects, n_frames = len(objs), len(rows)
                        tags = dict(round=round_index + 1, variant=variant, capacity=capacity)
                        passes.append(dict(**tags, sweeps=args.sweeps, frames=n_frames, objects=n_objects,
                                           wall_s=wall, objects_per_s=n_objects / wall, frames_per_s=n_frames / wall,
                                           amortized_ms_per_object=wall * 1e3 / n_objects,
                                           actual_batch_sizes={str(k): v for k, v in sorted(
                                               occupancy(records, capacity)['actual_batch_sizes'].items())},
                                           calls_per_sweep=occupancy(records, capacity)['calls'],
                                           peak_allocated_MiB=torch.cuda.max_memory_allocated(estimator.device) / 2**20,
                                           device_used_MiB_sample=(total - free) / 2**20,
                                           clocks=clock_agreement(wall, utc1 - utc0,
                                                                  None if raw0 is None else raw1 - raw0)))
                        frame_rows += [dict(**tags, **x) for x in rows]
                        object_rows += [dict(**tags, **x) for x in objs]
                        p = passes[-1]
                        print(f"{label}: {p['objects_per_s']:.2f} objects/s, "
                              f"{statistics_mean([x['frame_ms'] for x in rows]):.2f} ms/frame, "
                              f"clock {p['clocks']['status']}", flush=True)
                        write(output / 'passes.json', passes)
        summary.pop('active_pass', None)
        result = summarize(passes, frame_rows, object_rows)
        summary['configurations'] = result
        flags = sum(p['clocks']['status'] != 'OK' for p in passes)
        if flags:
            summary['issues'].append(f'{flags} pass(es) with host clock disagreement')
        summary['status'] = 'COMPLETE' if not summary['issues'] else 'REVIEW'
        lines = summary_lines(result) + ['', 'Numerical status per variant:'] + \
            [f'  {v}: {NUMERICAL_STATUS[v]}' for v in args.variants] + \
            [f'Identical plans not re-measured: {aliases}' if aliases else 'No identical plans skipped.',
             'Capacity 8 = whole frame here (4 or 6 objects); no actual batch 8/16 exists in this subset.',
             f'Status: {summary["status"]}' + (f' ({"; ".join(summary["issues"])})' if summary['issues'] else '')]
        (output / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        print('\n'.join(lines), flush=True)
    except Exception as exc:
        summary.update(status='OOM' if torch is not None and isinstance(exc, torch.OutOfMemoryError) else 'FAILED',
                       error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)
        write(output / 'passes.json', passes)
        for name, rows in (('frames.csv', frame_rows), ('objects.csv', object_rows)):
            if rows:
                with (output / name).open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)


def statistics_mean(values):
    return sum(values) / len(values)


if __name__ == '__main__':
    main()
