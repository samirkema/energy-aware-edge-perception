"""Four-way RADIO/MoE ablation; numerical checks precede all timing passes."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import inspect
from pathlib import Path
import statistics
import time

from f2g_moe_batched import BatchedMoeContext
import f2g_radio_trt as radio_adapter
from f2g_radio_trt import INDICES, REVISION, feature_check, prepare_engine, radio_context, replace_method
from profile_f2g_original import (COMPONENTS, COMPONENT_DEFINITIONS, ComponentRanges, digest,
                                  install_ranges, run_pass, stats, write_json)

VARIANTS = ('original', 'moe', 'radio', 'both')
# Each variant occupies each position once; every directed adjacency occurs once.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
STRICT = dict(rtol=1e-4, atol=1e-5)
# Predeclared single-example engineering checks, NOT labeled pose accuracy limits.
SANITY = dict(rotation_deg=1.0, translation_mm=1.0, size_max_mm=1.0, shape_rms_mm=1.0)
# Protocol v2, revised after diagnosing query-order changes. The original indexed
# criterion is retained in reports; RADIO uses bijective shape matching instead.
RADIO_SANITY_V2 = dict(rotation_deg=1.0, translation_mm=1.0, size_max_mm=1.0, shape_matched_rms_mm=1.0)


def round_order(index):
    return tuple(VARIANTS[i] for i in ORDERS[index % 4])


def strict_array(actual, expected):
    import numpy as np
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        return dict(passed=False, reason='shape mismatch, empty or nonfinite output')
    delta = a.astype(np.float64)-b.astype(np.float64)
    return dict(passed=bool(np.allclose(a, b, **STRICT)), max_abs=float(np.max(np.abs(delta))),
                rms=float(np.sqrt(np.mean(delta**2))))


def prediction_arrays(prediction):
    import numpy as np
    out = {}
    for key, shape in (('rotation', (3, 3)), ('translation_m', (3,)), ('size_m', (3,))):
        array = np.asarray(prediction[key], dtype=np.float64)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError('Invalid prediction field: ' + key)
        out[key] = array
    rotation = out['rotation']
    if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-3)
            or abs(np.linalg.det(rotation)-1) > 1e-3):
        raise ValueError('Invalid rotation matrix')
    if np.any(out['size_m'] <= 0):
        raise ValueError('Predicted object size must be positive')
    if 'points_cam_m' in prediction:
        array = np.asarray(prediction['points_cam_m'], dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
            raise ValueError('Invalid completed shape')
        out['points_cam_m'] = array
    return out


def compare_predictions(actual, expected):
    """Separate strict MoE equivalence from reduced-precision RADIO sanity limits."""
    import numpy as np
    a, b = prediction_arrays(actual), prediction_arrays(expected)
    if set(a) != set(b) or any(a[key].shape != b[key].shape for key in b):
        raise ValueError('Prediction fields/shapes differ')
    strict = {key: strict_array(a[key], b[key]) for key in b}
    # Project float32 rotation matrices to SO(3) before computing the relative angle.
    def rotation(matrix):
        u, _, vt = np.linalg.svd(matrix)
        return u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    relative = rotation(a['rotation']) @ rotation(b['rotation']).T
    differences = dict(rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1)))),
                       translation_mm=float(np.linalg.norm(a['translation_m']-b['translation_m'])*1000),
                       size_max_mm=float(np.max(np.abs(a['size_m']-b['size_m']))*1000))
    if 'points_cam_m' in b:
        distances = np.linalg.norm(a['points_cam_m']-b['points_cam_m'], axis=-1)*1000
        differences.update(shape_rms_mm=float(np.sqrt(np.mean(distances**2))),
                           shape_max_mm=float(np.max(distances)))
    failed = [k for k, limit in SANITY.items() if k in differences and differences[k] > limit]
    return dict(strict_passed=all(row['passed'] for row in strict.values()), strict_fields=strict,
                differences=differences,
                sanity_passed=not failed, failed_sanity_fields=failed)


def point_set_differences(actual, expected):
    """Order-independent distances in camera coordinates; diagnostic, not a gate.

    No alignment, registration or scale fitting is applied. Report both
    directions so a subset/collapsed cloud cannot hide behind one-way distance.
    """
    import numpy as np
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    for array in (a, b):
        if array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
            raise ValueError('Invalid point cloud for set-distance diagnostic')
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = None
    def nearest(source, target):
        if cKDTree is not None:
            return cKDTree(target).query(source, k=1)[0] * 1000
        # Dependency-free fallback, bounded intermediate memory for 8,192 points.
        result = []
        for start in range(0, len(source), 64):
            delta = source[start:start+64, None, :] - target[None, :, :]
            result.append(np.sqrt(np.min(np.sum(delta * delta, axis=-1), axis=1)))
        return np.concatenate(result) * 1000
    ab, ba = nearest(a, b), nearest(b, a)
    return dict(actual_to_reference_rms_mm=float(np.sqrt(np.mean(ab**2))),
                reference_to_actual_rms_mm=float(np.sqrt(np.mean(ba**2))),
                symmetric_rms_mm=float(np.sqrt((np.mean(ab**2) + np.mean(ba**2)) / 2)),
                symmetric_mean_mm=float((np.mean(ab) + np.mean(ba)) / 2),
                hausdorff_mm=float(max(np.max(ab), np.max(ba))),
                actual_to_reference_p95_mm=float(np.percentile(ab, 95)),
                reference_to_actual_p95_mm=float(np.percentile(ba, 95)),
                backend='scipy.cKDTree' if cKDTree is not None else 'numpy.chunked_exact',
                diagnostic_only=True)


def matched_shape_differences(actual, expected):
    """Minimum squared-distance bijection; no registration or many-to-one reuse."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not len(a):
        raise ValueError('Matched shape comparison requires equal nonempty Nx3 clouds')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Matched shape comparison requires finite points')
    rows, columns = linear_sum_assignment(cdist(a, b, metric='sqeuclidean'))
    distances = np.linalg.norm(a[rows] - b[columns], axis=1) * 1000
    return dict(shape_matched_rms_mm=float(np.sqrt(np.mean(distances**2))),
                shape_matched_max_mm=float(np.max(distances)),
                shape_matched_p95_mm=float(np.percentile(distances, 95)),
                matched_points_over_1mm=int(np.count_nonzero(distances > 1)),
                points=len(a), reordered_matches=int(np.count_nonzero(rows != columns)),
                method='minimum sum of squared distances, one-to-one, camera frame, no alignment')


def radio_sanity_v2(report, actual, expected):
    differences = {key: value for key, value in report['differences'].items()
                   if key in RADIO_SANITY_V2}
    matching = None
    if 'points_cam_m' in expected:
        matching = matched_shape_differences(actual['points_cam_m'], expected['points_cam_m'])
        differences['shape_matched_rms_mm'] = matching['shape_matched_rms_mm']
    failed = [key for key, limit in RADIO_SANITY_V2.items() if key in differences and differences[key] > limit]
    return dict(protocol='radio_sanity_v2_bijective_shape', passed=not failed,
                failed_fields=failed, differences=differences, shape_matching=matching,
                limits=RADIO_SANITY_V2,
                note='Criterion revised after point-order diagnosis; not independent accuracy validation.')


def assess_predictions(predictions, seeds):
    """Collect every seed/variant result before reporting validation failure."""
    reports, failures = {}, []
    for seed in seeds:
        for candidate, reference, strict in (('moe', 'original', True), ('both', 'radio', True),
                                              ('radio', 'original', False), ('both', 'moe', False)):
            actual, expected = predictions[candidate][seed], predictions[reference][seed]
            report = compare_predictions(actual, expected)
            if not strict and 'points_cam_m' in expected:
                report['point_set_diagnostics'] = point_set_differences(actual['points_cam_m'], expected['points_cam_m'])
            if not strict:
                report['radio_sanity_v2'] = radio_sanity_v2(report, actual, expected)
            label = f'{candidate}_vs_{reference}/seed={seed}'
            reports[label] = report
            if not (report['strict_passed'] if strict else report['radio_sanity_v2']['passed']):
                failures.append(label)
    return reports, failures


def save_validation_predictions(predictions, output):
    """Retain pose and full point clouds before any comparison can fail."""
    import numpy as np
    arrays, poses = {}, {}
    for variant, rows in predictions.items():
        poses[variant] = {}
        for seed, prediction in rows.items():
            checked = prediction_arrays(prediction)
            for key in checked:
                arrays[f'{variant}__seed_{seed}__{key}'] = np.asarray(prediction[key])
            poses[variant][str(seed)] = {key: value.tolist() for key, value in checked.items()
                                         if key != 'points_cam_m'}
    path = output / 'validation_predictions.npz'
    np.savez_compressed(path, **arrays)
    write_json(output / 'prediction_comparisons.json', poses)
    return dict(path=path.name, sha256=digest(path),
                key_format='<variant>__seed_<integer>__<prediction_field>')


def prepare_cached_engine(estimator, captures, args, output, torch):
    """Keep large TensorRT builds out of the process holding the F2G model.

    The adapter/cache identity stays unchanged. Export/ORT checks may prepare a
    new cache, but only the standalone builder is allowed to construct engines.
    """
    def require_engine(teammate, onnx_path, path, image_size, workspace_gb, mode):
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(
                'Cached RADIO engine is missing. ONNX checks are saved. '
                'Run run_f2g_radio_moe.sh with F2G_RADIO_MODE=' + mode +
                ' and --build-from-run ' + str(output) +
                ' to build separately before loading F2G.')
    with replace_method(radio_adapter, 'build_engine', require_engine):
        return prepare_engine(estimator, captures, args, output, torch)


def compare(estimator, predict, args, output, torch, np):
    from f2g_pose.transformer import MoeMlp
    radio = estimator.model.base_model.radio_encoder
    modules = [(name, module) for name, module in estimator.model.base_model.encoder.named_modules()
               if isinstance(module, MoeMlp)]
    if not modules or any(m.training for m in estimator.model.modules()):
        raise RuntimeError('Expected an eval-mode F2G model containing MoE blocks')
    if any(p.dtype != torch.float32 for p in estimator.model.parameters()):
        raise RuntimeError('Start with original FP32 weights; RADIO precision changes only inside TensorRT')
    original_seed = estimator.seed
    seeds = [original_seed+i for i in range(3)]
    image_size = estimator.config.get('image_size', 336)
    config = dict(teammate_revision=REVISION, variants=VARIANTS, radio_trt_mode=args.radio_trt_mode,
                  precision='FP32 model; TRT mode applies only to RADIO; PyTorch and TRT TF32 disabled',
                  preprocessing='original CPU preprocessing for all variants',
                  rounds=args.rounds, order=[round_order(i) for i in range(args.rounds)],
                  warmup=args.warmup, iterations=args.iterations, seeds=seeds,
                  strict_moe_tolerance=STRICT, radio_output_sanity_limits=RADIO_SANITY_V2,
                  validation_protocol='radio_sanity_v2_bijective_shape', legacy_indexed_limits=SANITY,
                  component_definitions=COMPONENT_DEFINITIONS,
                  moe_source_sha256=digest(Path(inspect.getsourcefile(MoeMlp))),
                  scripts={name: digest(Path(__file__).with_name(name)) for name in
                           ('benchmark_f2g_radio_moe.py', 'f2g_radio_trt.py', 'f2g_moe_batched.py', 'profile_f2g_original.py')},
                  scope='One repeated ROPE object, three sampling seeds, no labeled accuracy evaluation',
                  memory='PyTorch peak allocation EXCLUDES TensorRT allocations. Device-used samples include driver/other processes and are not peaks.')
    write_json(output/'integration_config.json', config)
    captures, predictions = {}, {name: {} for name in VARIANTS}
    validation = dict(status='RUNNING', feature_checks={}, moe_block_checks={}, comparisons={},
                      strict_moe_tolerance=STRICT, radio_output_sanity_limits=RADIO_SANITY_V2,
                      validation_protocol='radio_sanity_v2_bijective_shape', legacy_indexed_limits=SANITY,
                      shape_diagnostic_note='Bidirectional nearest-neighbor distances without registration; '
                                            'diagnostic only. RADIO gate uses one-to-one matched RMS, '
                                            '1 mm; old indexed check remains recorded. MoE stays strict.',
                      quality_claim='Reduced-precision sanity checks on one object; dataset accuracy is NOT measured')
    write_json(output/'correctness.json', validation)
    engine_path = None

    @contextmanager
    def variant_context(variant):
        with ExitStack() as stack:
            if variant in ('radio', 'both'):
                stack.enter_context(radio_context(radio, engine_path, estimator.device, image_size, torch))
            packed = stack.enter_context(BatchedMoeContext(modules)) if variant in ('moe', 'both') else None
            yield dict(packed_weight_MiB=packed.packed_bytes / 2**20 if packed else 0.0)

    def validate_moe_blocks(variant):
        captured, handles = {}, []
        def hook(name):
            def capture(module, inputs, result):
                if name in captured:
                    raise RuntimeError('MoE called more than once: ' + name)
                captured[name] = (inputs[0].detach().clone(), result.detach().clone())
            return capture
        try:
            for name, module in modules:
                handles.append(module.register_forward_hook(hook(name)))
            predict()
            for handle in handles:
                handle.remove()
            handles.clear()
            if set(captured) != {name for name, _ in modules}:
                raise RuntimeError('Not all MoE blocks executed')
            with BatchedMoeContext(modules) as packed, torch.inference_mode():
                for name, (x, expected) in captured.items():
                    actual = packed.adapters[name](x)
                    check = strict_array(actual.cpu().numpy(), expected.cpu().numpy())
                    validation['moe_block_checks'][variant+'/'+name] = check
                    if not check['passed']:
                        raise AssertionError('MoE block equivalence failed on ' + variant + '/' + name)
        finally:
            for handle in handles:
                handle.remove()
            captured.clear()

    try:
        print('Capturing original RADIO inputs and full predictions for three seeds...', flush=True)
        original_forward = radio.forward_intermediates
        for seed in seeds:
            estimator.seed = seed
            def capture_radio(x, *pos, **kw):
                if seed in captures:
                    raise RuntimeError('Expected one RADIO call per prediction')
                result = original_forward(x, *pos, **kw)
                if not isinstance(result, tuple) or len(result) != 2 or len(result[1]) != 3:
                    raise RuntimeError('Unexpected original RADIO output interface')
                captures[seed] = dict(x=x.detach().float().cpu().numpy().copy(),
                                      features=[f.detach().float().cpu().numpy().copy() for f in result[1]])
                return result
            with replace_method(radio, 'forward_intermediates', capture_radio):
                predictions['original'][seed] = predict()
            prediction_arrays(predictions['original'][seed])
        if set(captures) != set(seeds):
            raise RuntimeError('Missing actual RADIO captures')
        estimator.seed = original_seed
        engine_path = prepare_cached_engine(estimator, captures, args, output, torch)
        print('Checking TensorRT features, MoE math and full predictions...', flush=True)
        for seed in seeds:
            estimator.seed = seed
            restored = compare_predictions(predict(), predictions['original'][seed])
            validation['comparisons'][f'original_after_export/seed={seed}'] = restored
            if not restored['strict_passed']:
                raise AssertionError('ONNX export/build changed original prediction')
        estimator.seed = original_seed
        validate_moe_blocks('original-radio')
        with radio_context(radio, engine_path, estimator.device, image_size, torch) as runner:
            with torch.inference_mode():
                for seed, capture in captures.items():
                    x = torch.from_numpy(capture['x']).to(estimator.device)
                    features = runner.forward_intermediates(x, indices=INDICES)[1]
                    check = feature_check(capture['features'], [f.cpu().numpy() for f in features], 0.99, 0.10)
                    validation['feature_checks'][str(seed)] = check
                    if not check['passed']:
                        raise AssertionError('TensorRT feature sanity check failed; timing stopped')
            del features, x
            validate_moe_blocks('tensorrt-radio')
        del runner  # no TRT engine allocations retained in the original passes
        for variant in ('moe', 'radio', 'both'):
            with variant_context(variant):
                for seed in seeds:
                    estimator.seed = seed
                    predictions[variant][seed] = predict()
                    prediction_arrays(predictions[variant][seed])
        validation['prediction_artifact'] = save_validation_predictions(predictions, output)
        reports, failures = assess_predictions(predictions, seeds)
        validation['comparisons'].update(reports)
        validation['failed_comparisons'] = failures
        for label in failures:
            report = reports[label]
            failed_fields = report.get('radio_sanity_v2', {}).get('failed_fields', report['failed_sanity_fields'])
            print(f"{label}: failed sanity fields={failed_fields}; "
                  f"strict_passed={report['strict_passed']}", flush=True)
            if 'point_set_diagnostics' in report:
                unordered = report['point_set_diagnostics']
                print(f"  indexed shape RMS={report['differences']['shape_rms_mm']:.6f} mm; "
                      f"point-set RMS={unordered['symmetric_rms_mm']:.6f} mm; "
                      f"Hausdorff={unordered['hausdorff_mm']:.6f} mm (diagnostics only)", flush=True)
                matched = report['radio_sanity_v2']['shape_matching']
                print(f"  one-to-one matched RMS={matched['shape_matched_rms_mm']:.6f} mm "
                      f"(limit 1 mm); max={matched['shape_matched_max_mm']:.6f} mm", flush=True)
        if failures:
            raise AssertionError('Prediction checks failed: ' + ', '.join(failures) +
                                 '; all comparisons and raw predictions saved')
        validation['status'] = 'PASS_SANITY_ONLY; held-out accuracy remains unmeasured'
    except Exception as exc:
        validation.update(status='FAILED; timing stopped', error=repr(exc))
        raise
    finally:
        estimator.seed = original_seed
        captures.clear()
        write_json(output/'correctness.json', validation)
        predictions.clear()

    print('All checks passed. Timing original / MoE-only / RADIO-only / both...', flush=True)
    passes = []
    for index in range(args.rounds):
        for variant in round_order(index):
            torch.cuda.synchronize()
            start = time.perf_counter()
            with variant_context(variant) as state:
                torch.cuda.synchronize()
                preparation_s = time.perf_counter()-start
                for _ in range(args.warmup):
                    predict()
                torch.cuda.synchronize()
                free, total = torch.cuda.mem_get_info()
                _, report = run_pass(predict, torch, args.iterations, output, f'round-{index+1:02}-{variant}')
                report.update(state, round=index+1, variant=variant, preparation_s=preparation_s,
                              device_used_MiB_before=(total-free)/2**20)
                free, total = torch.cuda.mem_get_info()
                report['device_used_MiB_after'] = (total-free)/2**20
                passes.append(report)
                write_json(output/'timing_passes.json', passes)

    components = {}
    for variant in VARIANTS:
        with variant_context(variant):
            for _ in range(args.warmup):
                predict()
            reference = predict()
            with ComponentRanges(torch) as ranges:
                install_ranges(ranges, estimator)
                for _ in range(5):
                    ranges.begin()
                    measured = predict()
                    torch.cuda.synchronize()
                    ranges.collect()
                if not compare_predictions(measured, reference)['strict_passed']:
                    raise AssertionError('Component instrumentation changed prediction: '+variant)
                del measured, reference
                rows, report = run_pass(predict, torch, args.iterations, output, 'components-'+variant, ranges)
            report['cuda_timings'] = {k: stats([r[k+'_cuda_ms'] for r in rows]) for k in ('model', *COMPONENTS)}
            report['host_timings'] = {k: stats([r[k+'_host_ms'] for r in rows])
                                      for k in ('preprocess', 'upload', 'decode')}
            ordinary = statistics.mean(p['latency']['mean_ms'] for p in passes if p['variant'] == variant)
            report['instrumentation_difference_pct'] = 100*(report['latency']['mean_ms']/ordinary-1)
            components[variant] = report
            write_json(output/'component_comparison.json', components)

    means = {v: statistics.mean(p['latency']['mean_ms'] for p in passes if p['variant'] == v) for v in VARIANTS}
    comparisons = {}
    for candidate, reference in (('moe', 'original'), ('radio', 'original'), ('both', 'original'),
                                  ('both', 'radio'), ('both', 'moe')):
        ratios = []
        for index in range(1, args.rounds+1):
            pair = {p['variant']: p['latency']['mean_ms'] for p in passes if p['round'] == index}
            ratios.append(pair[reference]/pair[candidate])
        comparisons[candidate+'_vs_'+reference] = dict(median_paired_speedup=statistics.median(ratios), per_round=ratios)
    original_means = [p['latency']['mean_ms'] for p in passes if p['variant'] == 'original']
    drift = 100*(original_means[-1]/original_means[0]-1)
    issues = []
    if args.rounds % 4:
        issues.append('Order balance requires a multiple of four rounds')
    if abs(drift) > 10:
        issues.append('Original first/last drift exceeds 10%; repeat under stable conditions')
    if any(p['clocks']['status'] != 'OK' for p in passes+list(components.values())):
        issues.append('Host clock disagreement')
    if any(abs(p['instrumentation_difference_pct']) > 10 for p in components.values()):
        issues.append('A component pass differs by more than 10% from ordinary timing')
    report = dict(status='REVIEW' if issues else 'COMPARISON_COMPLETE', issues=issues,
                  correctness=validation['status'], mean_latency_ms=means, comparisons=comparisons,
                  original_drift_pct=drift, peak_torch_allocated_MiB={v: max(p['peak_allocated_MiB'] for p in passes
                                                                                 if p['variant']==v) for v in VARIANTS},
                  memory_scope=config['memory'], scope=config['scope'])
    write_json(output/'summary.json', report)
    lines = ['F2G four-way comparison (RADIO TensorRT '+args.radio_trt_mode+', rest FP32)',
             'Checks: '+validation['status'], '', 'Variant      prediction ms   RADIO ms    MoE ms']
    for variant in VARIANTS:
        timing = components[variant]['cuda_timings']
        lines.append(f"{variant:<12} {means[variant]:12.3f} {timing['radio']['mean_ms']:10.3f} {timing['moe']['mean_ms']:9.3f}")
    lines += ['', *[f"{k}: {v['median_paired_speedup']:.3f}x median paired speedup" for k, v in comparisons.items()],
              '', 'RADIO/MoE columns are separate diagnostic CUDA-event passes, including stream gaps.',
              'Engine build, weight packing and variant switching are outside warmed prediction timing.',
              config['memory'], config['scope'], *['REVIEW: '+issue for issue in issues]]
    (output/'summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'+'\n'.join(lines)+'\nSaved comparison: '+str(output), flush=True)
