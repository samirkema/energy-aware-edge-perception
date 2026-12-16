"""Reuse a validated batch-one FP32 RADIO engine in the official evaluator."""
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path


def validation_gate(info, correctness, integration, summary):
    identity = info['identity']
    if identity.get('mode') != 'fp32' or identity.get('tf32') is not False or identity.get('batch') != 1:
        raise ValueError('Accuracy requires the validated batch-1 FP32/TF32-off RADIO engine')
    if integration.get('radio_trt_mode') != 'fp32':
        raise ValueError('Reference integration was not FP32')
    if summary.get('status') != 'COMPARISON_COMPLETE' or summary.get('issues'):
        raise ValueError('Use the completed, unflagged four-way reference run')
    if not correctness.get('status', '').startswith('PASS') or correctness.get('failed_comparisons') != []:
        raise ValueError('Reference prediction checks did not pass')
    seeds = integration.get('seeds', [])
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError('Three distinct validation seeds required')
    for seed in seeds:
        if correctness.get('feature_checks', {}).get(str(seed), {}).get('passed') is not True:
            raise ValueError('Missing/failed TensorRT feature check')
        for comparison, strict in (('moe_vs_original', True), ('both_vs_radio', True),
                                   ('radio_vs_original', False), ('both_vs_moe', False)):
            check = correctness.get('comparisons', {}).get(f'{comparison}/seed={seed}', {})
            passed = check.get('strict_passed') if strict else check.get('radio_sanity_v2', {}).get('passed')
            if passed is not True:
                raise ValueError('Missing/failed reference comparison: ' + comparison)


def checked_engine(reference, root, current, torch):
    import tensorrt as trt
    import f2g_radio_trt as radio
    from build_f2g_radio_engine import checked_export, check_runtime
    from profile_f2g_original import digest
    read = lambda name: json.loads((reference / name).read_text(encoding='utf-8'))
    info, source, cache = checked_export(reference, root)
    correctness, integration, summary = read('correctness.json'), read('integration_config.json'), read('summary.json')
    validation_gate(info, correctness, integration, summary)
    identity = info['identity']
    if identity['integration_sha256'] != digest(Path(radio.__file__)):
        raise ValueError('Accuracy requires the current adapter, not a legacy cache')
    actual = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                  capability=list(torch.cuda.get_device_capability(0)))
    check_runtime(identity, actual, trt.__version__)
    weights = {current['arguments']['checkpoint']: current['checkpoint_sha256'],
               current['arguments']['radio_checkpoint']: current['radio_checkpoint_sha256']}
    if weights != identity['weights']:
        raise ValueError('Model weights differ from validated RADIO reference')
    tree = hashlib.sha256()
    repo = Path(current['arguments']['radio_repository'])
    for path in sorted(repo.rglob('*.py')):
        tree.update(str(path.relative_to(repo)).encode())
        tree.update(bytes.fromhex(digest(path)))
    if tree.hexdigest() != identity['radio_source_sha256']:
        raise ValueError('RADIO source differs from the engine reference')
    for name, expected in integration['scripts'].items():
        if digest(Path(__file__).with_name(name)) != expected:
            raise ValueError('Reference integration script changed: ' + name)
    engine = cache / 'radio.engine'
    if not info.get('engine_sha256') or digest(engine) != info['engine_sha256']:
        raise ValueError('RADIO engine missing or changed')
    return engine, dict(reference=str(reference), engine=str(engine), engine_sha256=info['engine_sha256'],
                        identity=identity, source=str(source),
                        scope='Reused previously validated local FP32 engine; no export/build or timing claim')


@contextmanager
def patched_radio_estimator(owner, engine, image_size, torch, radio_factory=None, replace=None):
    if radio_factory is None or replace is None:
        from f2g_radio_trt import radio_context, replace_method
        radio_factory, replace = radio_context, replace_method
    original = owner.PoseEstimator
    audit = dict(estimators=0, calls=0, input_shapes={}, engine=str(engine), image_size=image_size)
    with ExitStack() as stack:
        class WithRadio(original):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if self.config.get('image_size') != image_size:
                    raise ValueError('Estimator crop size differs from validated engine')
                radio = self.model.base_model.radio_encoder
                stack.enter_context(radio_factory(radio, engine, self.device, image_size, torch))
                forward = radio.forward_intermediates
                def counted(x, *a, **kw):
                    result = forward(x, *a, **kw)
                    audit['calls'] += 1
                    shape = str(tuple(x.shape))
                    audit['input_shapes'][shape] = audit['input_shapes'].get(shape, 0) + 1
                    return result
                stack.enter_context(replace(radio, 'forward_intermediates', counted))
                audit['estimators'] += 1
        owner.PoseEstimator = WithRadio
        try:
            yield audit
        finally:
            owner.PoseEstimator = original


def compare_combined(reference, current):
    from f2g_accuracy_moe import compare_saved
    result = compare_saved(reference, current)
    result['combined_auc50_percent'] = result.pop('moe_auc50_percent')
    result['status'] = 'ACCURACY_MEASURED'
    result['strict_check_role'] = 'Diagnostic for original vs RADIO+MoE; TensorRT is not required to be strictly numerically equivalent.'
    result['accuracy_acceptance'] = 'Report measured AUC50 and its change; no acceptable accuracy-loss margin has been predefined.'
    return result
