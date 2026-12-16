"""Build a separate dynamic batch 1/4/6 FP32 RADIO engine without loaded F2G."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import sys

from build_f2g_radio_engine import checked_export, runtime_probe, check_runtime
from f2g_accuracy_radio import validation_gate
from f2g_radio_batch import export_hashes, batch_identity, cache_key, build_batch_engine
from profile_f2g_original import digest, write_json


def require_preflight(folder):
    report = json.loads((folder / 'summary.json').read_text())
    if (folder / 'exit_code.txt').read_text().strip() != '0' or report.get('status') != 'PASS' or report.get('failures'):
        raise ValueError('Successful original/MoE batch preflight required')
    expected = {f'{variant}-capacity-{b}' for variant in ('original', 'moe') for b in (1, 2, 4, 8, 16)}
    if set(report['passes']) != expected or not all(p.get('passed') for p in report['passes'].values()):
        raise ValueError('Incomplete batch preflight')
    for name in ('run_f2g_batch_preflight.py', 'f2g_frame_batches.py', 'f2g_moe_batched.py', 'f2g_accuracy_moe.py'):
        if digest(folder / name) != digest(Path(__file__).with_name(name)):
            raise ValueError('Preflight source changed: ' + name)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'from-run', 'preflight', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='PREPARING', preflight=str(args.preflight), from_run=str(args.from_run),
                  note='Engine build only; batch feature/prediction checks and timing are pending.')
    try:
        require_preflight(args.preflight)
        info, _, source_cache = checked_export(args.from_run, root)
        read = lambda name: json.loads((args.from_run / name).read_text())
        validation_gate(info, read('correctness.json'), read('integration_config.json'), read('summary.json'))
        assets = export_hashes(source_cache)
        if not info.get('onnx_sha256') or assets['radio.onnx'] != info['onnx_sha256']:
            raise ValueError('Missing/mismatched checked ONNX hash')
        identity = batch_identity(info['identity'], assets)
        cache = root / 'weights/radio-batch-cache' / cache_key(identity)
        if cache.is_symlink():
            raise ValueError('Unexpected batch cache symlink')
        cache.mkdir(parents=True, exist_ok=True)
        if (cache / 'identity.json').exists() and json.loads((cache / 'identity.json').read_text()) != identity:
            raise ValueError('Existing batch cache identity mismatch')
        write_json(cache / 'identity.json', identity)
        report.update(identity=identity, cache=str(cache), source_cache=str(source_cache))
        for name in ('build_f2g_radio_batch.py', 'f2g_radio_batch.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        print('Checking GPU/runtime in an isolated short process...', flush=True)
        actual = runtime_probe()
        import tensorrt as trt
        check_runtime(info['identity'], actual, trt.__version__)
        if 'torch' in sys.modules or 'f2g_pose' in sys.modules:
            raise RuntimeError('Do not retain Torch/F2G in the engine builder')
        engine = cache / 'radio.engine'
        if engine.is_symlink() or engine.with_suffix('.tmp.engine').is_symlink():
            raise ValueError('Unexpected engine artifact symlink')
        report.update(status='BUILDING', runtime=actual, reused_engine=engine.exists())
        write_json(output / 'build_status.json', report)
        if engine.exists():
            published = json.loads((cache / 'engine.json').read_text())
            if published != dict(engine_sha256=digest(engine)):
                raise ValueError('Existing engine changed or incomplete publication')
            print('Reusing separate batch 1-6 RADIO FP32 engine.', flush=True)
        else:
            print('Building separate RADIO FP32 engine: min/opt/max batch 1/4/6, workspace 2 GiB. This may take several minutes.', flush=True)
            build_batch_engine(source_cache / 'radio.onnx', engine, info['identity']['image_size'], trt)
            if export_hashes(source_cache) != assets:
                raise ValueError('ONNX/sidecars changed while building')
            write_json(cache / 'engine.json', dict(engine_sha256=digest(engine)))
        report.update(status='ENGINE_READY_CHECKS_PENDING', engine_sha256=digest(engine))
        print('Batch engine built. Next process checks features and full pose/size predictions.', flush=True)
    except BaseException as exc:
        report.update(status='FAILED', error=repr(exc))
        raise
    finally:
        write_json(output / 'build_status.json', report)


if __name__ == '__main__':
    main()
