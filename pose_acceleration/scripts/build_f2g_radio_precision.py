"""Build one reduced-precision (TF32 / FP16 / mixed) RADIO batch 1/4/6 engine without loaded F2G."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import sys

from build_f2g_radio_batch import require_preflight
from build_f2g_radio_engine import checked_export, runtime_probe, check_runtime
from f2g_accuracy_radio import validation_gate
from f2g_radio_batch import export_hashes
from f2g_radio_precision import MODES, precision_identity, cache_key, build_precision_engine, digest
from profile_f2g_original import write_json


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'from-run', 'preflight', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='PREPARING', mode=args.mode, from_run=str(args.from_run), preflight=str(args.preflight),
                  note='Engine build only; predictions and AUC50 decision follow in separate processes.')
    try:
        require_preflight(args.preflight)
        info, _, source_cache = checked_export(args.from_run, root)
        read = lambda name: json.loads((args.from_run / name).read_text())
        validation_gate(info, read('correctness.json'), read('integration_config.json'), read('summary.json'))
        assets = export_hashes(source_cache)
        if not info.get('onnx_sha256') or assets['radio.onnx'] != info['onnx_sha256']:
            raise ValueError('Missing/mismatched checked ONNX hash')
        identity = precision_identity(info['identity'], assets, args.mode, Path(__file__).parent)
        cache = root / 'weights/radio-precision-cache' / cache_key(identity)
        if cache.is_symlink():
            raise ValueError('Unexpected precision cache symlink')
        cache.mkdir(parents=True, exist_ok=True)
        if (cache / 'identity.json').exists() and json.loads((cache / 'identity.json').read_text()) != identity:
            raise ValueError('Existing precision cache identity mismatch')
        write_json(cache / 'identity.json', identity)
        report.update(identity=identity, cache=str(cache), source_cache=str(source_cache))
        for name in ('build_f2g_radio_precision.py', 'f2g_radio_precision.py'):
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
            if json.loads((cache / 'engine.json').read_text()) != dict(engine_sha256=digest(engine)):
                raise ValueError('Existing engine changed or incomplete publication')
            print(f'Reusing {args.mode} RADIO engine.', flush=True)
        else:
            print(f'Building {args.mode} RADIO engine: batch 1/4/6, workspace 2 GiB. This may take several minutes.', flush=True)
            report['fp32_pinned_layers'] = build_precision_engine(source_cache / 'radio.onnx', engine,
                                                                  info['identity']['image_size'], trt, args.mode)
            if export_hashes(source_cache) != assets:
                raise ValueError('ONNX/sidecars changed while building')
            write_json(cache / 'engine.json', dict(engine_sha256=digest(engine)))
        report.update(status='ENGINE_READY_ACCURACY_PENDING', engine_sha256=digest(engine))
        print(f'{args.mode} engine ready.', flush=True)
    except BaseException as exc:
        report.update(status='FAILED', error=repr(exc))
        raise
    finally:
        write_json(output / 'build_status.json', report)


if __name__ == '__main__':
    main()
