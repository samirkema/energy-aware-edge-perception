"""CPU regression tests for build recovery; no TensorRT performance claims."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import build_f2g_radio_engine as recovery
import f2g_radio_trt as adapter
from profile_f2g_original import digest, write_json


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / 'snapshot/source'
        module = self.source / 'evaluation/bench/pose_trt.py'
        module.parent.mkdir(parents=True)
        module.write_text('# pinned exporter fixture\n')
        (self.source.parent / 'commit.txt').write_text(adapter.REVISION)
        self.identity = dict(teammate_revision=adapter.REVISION, exporter_sha256=digest(module),
                             integration_sha256=digest(Path(adapter.__file__)), image_size=336,
                             batch=1, tf32=False, export_variant='eager-attn', mode='fp16',
                             workspace_gb=2.0, versions={'tensorrt': '10.9.0.34'},
                             torch='2.7.1+cu128', cuda='12.8', gpu='test GPU', capability=[12, 0])
        key = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()[:24]
        self.cache = self.root / 'weights/radio-integration-cache' / key
        self.cache.mkdir(parents=True)
        write_json(self.cache / 'identity.json', self.identity)
        (self.cache / 'radio.onnx').write_bytes(b'onnx fixture')
        check = dict(passed=True, min_cosine=.999, max_relative_l2=.01,
                     layers={name: {'passed': True} for name in adapter.OUTPUTS})
        self.info = dict(identity=self.identity, source=str(self.source), cache=str(self.cache),
                         checks={str(i): deepcopy(check) for i in range(3)})
        self.run = self.root / 'previous-run'
        self.run.mkdir()
        self.save_info()

    def save_info(self):
        write_json(self.run / 'radio_setup.json', self.info)

    def test_accepts_validated_export_and_rejects_failed_or_missing_checks(self):
        _, _, cache = recovery.checked_export(self.run, self.root)
        self.assertEqual(cache, self.cache)
        self.info['checks']['1']['layers']['layer16']['passed'] = False
        self.save_info()
        with self.assertRaisesRegex(ValueError, 'ONNX feature checks'):
            recovery.checked_export(self.run, self.root)
        del self.info['checks']['1']
        self.save_info()
        with self.assertRaisesRegex(ValueError, 'ONNX feature checks'):
            recovery.checked_export(self.run, self.root)

    def test_rejects_stale_exporter_and_changed_onnx(self):
        self.info['onnx_sha256'] = 'incorrect'
        self.save_info()
        with self.assertRaisesRegex(ValueError, 'ONNX hash'):
            recovery.checked_export(self.run, self.root)
        del self.info['onnx_sha256']
        self.save_info()
        (self.source / 'evaluation/bench/pose_trt.py').write_text('# changed\n')
        with self.assertRaisesRegex(ValueError, 'exporter_sha256'):
            recovery.checked_export(self.run, self.root)

    def test_rejects_wrong_cache_and_mismatched_identity(self):
        self.info['cache'] = str(self.run)
        self.save_info()
        with self.assertRaisesRegex(ValueError, 'Cache path'):
            recovery.checked_export(self.run, self.root)
        self.info['cache'] = str(self.cache)
        self.save_info()
        write_json(self.cache / 'identity.json', {**self.identity, 'workspace_gb': 1})
        with self.assertRaisesRegex(ValueError, 'Cache identity'):
            recovery.checked_export(self.run, self.root)

    def test_runtime_mismatch_is_rejected(self):
        actual = {name: self.identity[name] for name in ('torch', 'cuda', 'gpu', 'capability')}
        recovery.check_runtime(self.identity, actual, '10.9.0.34')
        for name in actual:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Runtime differs'):
                recovery.check_runtime(self.identity, {**actual, name: 'different'}, '10.9.0.34')
        with self.assertRaisesRegex(ValueError, 'TensorRT version'):
            recovery.check_runtime(self.identity, actual, 'other')

    def test_unknown_adapter_revision_is_rejected(self):
        self.info['identity']['integration_sha256'] = 'unreviewed'
        self.save_info()
        with self.assertRaisesRegex(ValueError, 'integration_sha256'):
            recovery.checked_export(self.run, self.root)

    def test_explicit_fp32_control_reuses_onnx_but_not_fp16_engine(self):
        (self.cache / 'radio.engine').write_bytes(b'fp16 engine')
        info, target = recovery.reuse_onnx_for_fixed_adapter(self.info, self.cache, 'fp32')
        self.assertEqual(info['identity']['mode'], 'fp32')
        self.assertEqual(self.info['identity']['mode'], 'fp16')
        self.assertNotEqual(target, self.cache)
        self.assertFalse((target / 'radio.engine').exists())
        self.assertEqual((target / 'radio.onnx').read_bytes(), (self.cache / 'radio.onnx').read_bytes())
        self.assertEqual((self.cache / 'radio.engine').read_bytes(), b'fp16 engine')
        self.assertEqual(recovery.reuse_onnx_for_fixed_adapter(self.info, self.cache, 'fp32')[1], target)

    def test_legacy_export_reused_in_new_cache_without_old_engine(self):
        self.identity['integration_sha256'] = recovery.LEGACY_ADAPTER_SHA256
        key = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()[:24]
        legacy_cache = self.cache.with_name(key)
        self.cache.rename(legacy_cache)
        self.cache = legacy_cache
        self.info['cache'] = str(legacy_cache)
        self.save_info()
        write_json(legacy_cache / 'identity.json', self.identity)
        (legacy_cache / 'radio.engine').write_bytes(b'old engine')
        (legacy_cache / 'radio.tmp.engine').write_bytes(b'incomplete engine')
        (legacy_cache / 'data').mkdir()
        (legacy_cache / 'data/weights.bin').write_bytes(b'external ONNX data')
        original_identity = (legacy_cache / 'identity.json').read_bytes()
        info, _, cache = recovery.checked_export(self.run, self.root)
        # Exercise the copy fallback as well as preservation of sidecar paths.
        with patch.object(recovery.os, 'link', side_effect=OSError('links unavailable')):
            migrated, target = recovery.reuse_onnx_for_fixed_adapter(info, cache)
        self.assertNotEqual(target, legacy_cache)
        self.assertEqual(migrated['identity']['integration_sha256'], digest(Path(adapter.__file__)))
        self.assertEqual(migrated['previous_cache'], str(legacy_cache))
        self.assertEqual((target / 'radio.onnx').read_bytes(), b'onnx fixture')
        self.assertEqual((target / 'data/weights.bin').read_bytes(), b'external ONNX data')
        self.assertFalse((target / 'radio.engine').exists())
        self.assertFalse((target / 'radio.tmp.engine').exists())
        self.assertEqual((legacy_cache / 'identity.json').read_bytes(), original_identity)
        self.assertEqual((legacy_cache / 'radio.engine').read_bytes(), b'old engine')
        self.assertEqual(recovery.reuse_onnx_for_fixed_adapter(info, cache)[1], target)
        (target / 'data/weights.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Destination export differs'):
            recovery.reuse_onnx_for_fixed_adapter(info, cache)

    def test_isolated_build_records_success_or_failure_without_changing_onnx(self):
        actual = {name: self.identity[name] for name in ('torch', 'cuda', 'gpu', 'capability')}
        original_hash = digest(self.cache / 'radio.onnx')
        for fail in (False, True):
            output = self.root / ('success' if not fail else 'failure')
            def build(teammate, onnx_path, path, size, workspace, mode):
                self.assertNotIn('torch', sys.modules)
                self.assertNotIn('f2g_pose', sys.modules)
                self.assertEqual((size, workspace, mode), (336, 2.0, 'fp16'))
                if fail:
                    raise RuntimeError('simulated build failure')
                path.write_bytes(b'engine fixture')
            argv = ['--from-run', str(self.run), '--root', str(self.root), '--output', str(output)]
            with patch.object(recovery, 'runtime_probe', return_value=actual), \
                 patch.dict(sys.modules, tensorrt=SimpleNamespace(__version__='10.9.0.34')), \
                 patch.object(adapter, 'load_teammate', return_value=object()), \
                 patch.object(adapter, 'build_engine', side_effect=build):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, 'simulated'):
                        recovery.main(argv)
                else:
                    recovery.main(argv)
            report = recovery.read_json(output / 'build_status.json')
            self.assertEqual(report['status'], 'FAILED' if fail else 'ENGINE_READY_CHECKS_PENDING')
            self.assertEqual((output / 'build_summary.json').exists(), not fail)
            self.assertEqual(digest(self.cache / 'radio.onnx'), original_hash)


if __name__ == '__main__':
    unittest.main(verbosity=2)
