#!/usr/bin/env python3
"""Build a previously checked RADIO ONNX in a process without F2G/PyTorch.

The short runtime probe runs in a child that exits before TensorRT is imported.
Reuse checked ONNX across the reviewed profile-setter fix, with a new cache
identity. The subsequent benchmark still rechecks ONNX and TensorRT outputs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import f2g_radio_trt as radio_trt
from profile_f2g_original import digest, write_json

# This exact adapter revision differs only in builder-side profile validation;
# its exporter and numerical settings are compatible with the corrected build.
LEGACY_ADAPTER_SHA256 = '599c6d356ab0395a5beef5fc59e9aa5ccaea6215655c0bf3eaac7be3ca7360d4'


def read_json(path):
    return json.loads(path.read_text())


def checked_export(from_run, root):
    """Reject stale/mismatched provenance before writing to an existing cache."""
    info = read_json(from_run / 'radio_setup.json')
    identity = info['identity']
    source, module = radio_trt.source_files(info['source'])
    expected = dict(teammate_revision=radio_trt.REVISION, exporter_sha256=digest(module), batch=1,
                    tf32=False, export_variant='eager-attn')
    for name, value in expected.items():
        if identity.get(name) != value:
            raise ValueError('Export identity mismatch: ' + name)
    if identity.get('integration_sha256') not in (digest(Path(radio_trt.__file__)), LEGACY_ADAPTER_SHA256):
        raise ValueError('Export identity mismatch: integration_sha256')
    size, workspace = identity['image_size'], identity['workspace_gb']
    if not isinstance(size, int) or size < 1 or not math.isfinite(workspace) or workspace <= 0:
        raise ValueError('Invalid image size or workspace in export identity')
    if identity['mode'] not in ('fp16', 'mixed', 'fp32'):
        raise ValueError('Invalid precision mode in export identity')
    checks = info.get('checks', {})
    if len(checks) != 3 or not all(
        check.get('passed') is True and
        check.get('min_cosine') == .999 and check.get('max_relative_l2') == .01 and
        set(check.get('layers', {})) == set(radio_trt.OUTPUTS) and
        all(layer.get('passed') is True for layer in check['layers'].values())
        for check in checks.values()
    ):
        raise ValueError('Three successful ONNX feature checks are required')
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    cache_root = (root / 'weights/radio-integration-cache').resolve(strict=True)
    cache = Path(info['cache']).resolve(strict=True)
    if cache.parent != cache_root or cache.name != key:
        raise ValueError('Cache path does not match this F2G root and export identity')
    if read_json(cache / 'identity.json') != identity:
        raise ValueError('Cache identity differs from the checked export')
    for filename in ('radio.onnx', 'radio.engine', 'radio.tmp.engine'):
        if (cache / filename).is_symlink():
            raise ValueError('Expected a regular cache artifact: ' + filename)
    if not (cache / 'radio.onnx').is_file():
        raise ValueError('Cached radio.onnx is missing; rerun the export')
    if info.get('onnx_sha256') and digest(cache / 'radio.onnx') != info['onnx_sha256']:
        raise ValueError('Cached ONNX hash differs from the checked export')
    return info, source, cache


def reuse_onnx_for_fixed_adapter(info, cache, mode=None):
    """Preserve old artifacts; carry only export assets into the new cache."""
    identity = dict(info['identity'], integration_sha256=digest(Path(radio_trt.__file__)))
    if mode is not None:
        if mode not in ('fp16', 'mixed', 'fp32'):
            raise ValueError('Invalid requested TensorRT mode')
        identity['mode'] = mode
    if identity == info['identity']:
        return info, cache
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    target = cache.parent / key
    assets = []
    # Keep any ONNX external-data sidecars at their original relative locations.
    # Never reuse a serialized engine across this adapter revision change.
    for path in cache.rglob('*'):
        if path.is_symlink():
            raise ValueError('Unexpected symlink in ONNX export cache: ' + str(path))
        if path.is_file() and path != cache / 'identity.json' and path.suffix != '.engine':
            assets.append(path.relative_to(cache))
    if target.is_symlink():
        raise ValueError('Expected a regular destination cache directory')
    if target.exists():
        if read_json(target / 'identity.json') != identity:
            raise ValueError('Destination cache identity mismatch')
        for relative in assets:
            candidate = target / relative
            if not candidate.resolve().is_relative_to(target.resolve()) or candidate.is_symlink():
                raise ValueError('Unexpected destination cache asset path')
            if not candidate.is_file() or digest(candidate) != digest(cache / relative):
                raise ValueError('Destination export differs: ' + str(relative))
    else:
        # Publish the directory only once all linked/copied assets are ready.
        with tempfile.TemporaryDirectory(prefix='.onnx-reuse-', dir=cache.parent) as temporary:
            staging = Path(temporary)
            for relative in assets:
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(cache / relative, destination)
                except OSError:
                    shutil.copy2(cache / relative, destination)
            write_json(staging / 'identity.json', identity)
            staging.rename(target)
    print('Reusing checked ONNX in the requested build cache: ' + str(target), flush=True)
    return dict(info, identity=identity, cache=str(target), previous_cache=str(cache)), target


def runtime_probe():
    # CUDA device 0 follows CUDA_VISIBLE_DEVICES, just as the benchmark does.
    # Do not import torch into the build process: let this child fully exit.
    code = (
        "import json, torch; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, "
        "gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0))))"
    )
    result = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError('Runtime probe failed: ' + result.stderr + result.stdout)
    return json.loads(result.stdout)


def check_runtime(identity, actual, tensorrt_version):
    for name in ('torch', 'cuda', 'gpu', 'capability'):
        if actual.get(name) != identity[name]:
            raise ValueError('Runtime differs from the export: ' + name)
    if tensorrt_version != identity['versions']['tensorrt']:
        raise ValueError('TensorRT version differs from the export')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-run', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('fp16', 'mixed', 'fp32'),
                        help='Explicit precision control; reuse ONNX, build a separate mode-specific engine')
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = dict(status='PREPARING', created_utc=datetime.now(timezone.utc).isoformat(),
                  from_run=str(args.from_run), builder_script_sha256=digest(Path(__file__)),
                  note='Engine preparation only; benchmark numerical checks and timings are pending.')
    try:
        write_json(output / 'build_status.json', report)
        info, source, cache = checked_export(args.from_run.expanduser().resolve(),
                                             args.root.expanduser().resolve())
        info, cache = reuse_onnx_for_fixed_adapter(info, cache, args.mode)
        identity = info['identity']
        report.update(identity=identity, cache=str(cache), source=str(source),
                      onnx_sha256=digest(cache / 'radio.onnx'),
                      prior_onnx_hash_recorded=bool(info.get('onnx_sha256')),
                      previous_cache=info.get('previous_cache'),
                      reused_engine=(cache / 'radio.engine').is_file())
        print('Checking GPU/runtime in a short separate process...', flush=True)
        actual = runtime_probe()
        import tensorrt as trt
        check_runtime(identity, actual, trt.__version__)
        teammate = radio_trt.load_teammate(source)
        if 'torch' in sys.modules or 'f2g_pose' in sys.modules:
            raise RuntimeError('The isolated builder must not retain PyTorch/F2G')
        report.update(runtime=actual, status='BUILDING')
        write_json(output / 'build_status.json', report)
        print('Building/reusing RADIO engine without a loaded F2G model; '
              f"mode={identity['mode']}, workspace={identity['workspace_gb']} GiB.", flush=True)
        radio_trt.build_engine(teammate, cache / 'radio.onnx', cache / 'radio.engine',
                               identity['image_size'], identity['workspace_gb'], identity['mode'])
        if not (cache / 'radio.engine').is_file() or not (cache / 'radio.engine').stat().st_size:
            raise RuntimeError('Engine build did not produce a nonempty file')
        report.update(status='ENGINE_READY_CHECKS_PENDING', engine_sha256=digest(cache / 'radio.engine'))
    except BaseException as exc:
        report.update(status='FAILED', error=repr(exc))
        raise
    finally:
        report['elapsed_s'] = time.perf_counter() - start
        write_json(output / 'build_status.json', report)
    write_json(output / 'build_summary.json', report)
    print('Engine ready. Continue with the four-way benchmark and its numerical checks.', flush=True)


if __name__ == '__main__':
    main()
