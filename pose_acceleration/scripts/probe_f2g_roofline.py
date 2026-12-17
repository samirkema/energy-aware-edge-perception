"""Roofline inputs for F2G-Pose on this GPU (diagnostic; times come from the saved profiles).

1. Ceilings measured here: FP32 GEMM (TF32 off), FP16 tensor-core GEMM (cuBLAS), DRAM copy bandwidth.
2. Work per component over the 186-object subset in whole-frame batches (PyTorch FP32 model):
   GEMM/conv/attention FLOPs from torch.utils.flop_counter.FlopCounterMode (elementwise ops are
   not counted), parameter bytes, and boundary activation bytes (inputs + outputs of each call).
   'Minimum traffic' = parameters read once per call + boundary activations: an optimistic lower
   bound, so arithmetic intensity is an upper bound. Components: RADIO, DGCNN, MoE (dense
   execution = original and batched; sparse = f2g_moe_sparse), Transformer excluding MoE, whole model.
No timing claims; no TensorRT; inputs identical to the validated subset (checked against the preflight).
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from check_f2g_radio_batch import check_preflight_identity
from f2g_frame_batches import frame_batches
from run_f2g_batch_preflight import validate_inputs, write

KEYS = ('points', 'rgb', 'rows', 'columns')
CAPACITY = 8
_ABSENT = object()


def tensor_bytes(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(v) for v in value)
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    return 0


class Instrument:
    """Patch bound methods; count FLOPs (non-nested) and boundary bytes per label."""
    def __init__(self, flops):
        self.flops, self.patches, self.stats = flops, [], {}

    def wrap(self, obj, name, label):
        original, previous = getattr(obj, name), vars(obj).get(name, _ABSENT)

        def wrapper(*args, **kwargs):
            if self.flops:
                from torch.utils.flop_counter import FlopCounterMode
                with FlopCounterMode(display=False) as counter:
                    out = original(*args, **kwargs)
                flops = counter.get_total_flops()
            else:
                out, flops = original(*args, **kwargs), 0
            s = self.stats.setdefault(label, dict(calls=0, flops=0, input_bytes=0, output_bytes=0))
            s['calls'] += 1
            s['flops'] += int(flops)
            s['input_bytes'] += tensor_bytes(args) + tensor_bytes(kwargs)
            s['output_bytes'] += tensor_bytes(out)
            return out
        setattr(obj, name, wrapper)
        self.patches.append((obj, name, previous))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for obj, name, previous in reversed(self.patches):
            if previous is _ABSENT:
                delattr(obj, name)
            else:
                setattr(obj, name, previous)
        self.patches.clear()


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'preflight', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = dict(status='STARTING', scope=__doc__.strip().splitlines()[0])
    torch = None
    try:
        for name in (Path(__file__).name, 'f2g_moe_sparse.py', 'f2g_moe_batched.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device('cuda:0')

        def timed(fn, reps):
            for _ in range(3):
                fn()
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(reps):
                fn()
            torch.cuda.synchronize(device)
            return (time.perf_counter() - start) / reps

        # ---------------- 1. ceilings ----------------
        ceilings = {}
        for label, dtype in (('fp32_gemm_tflops', torch.float32), ('fp16_tensor_gemm_tflops', torch.float16)):
            best = 0.0
            for n in (2048, 4096, 8192):
                a = torch.randn(n, n, device=device, dtype=dtype)
                b = torch.randn(n, n, device=device, dtype=dtype)
                seconds = timed(lambda: a @ b, 10 if n == 8192 else 30)
                best = max(best, 2 * n ** 3 / seconds / 1e12)
                del a, b
            ceilings[label] = best
        x = torch.empty(256 * 2 ** 20, device=device, dtype=torch.float32)  # 1 GiB
        y = torch.empty_like(x)
        seconds = timed(lambda: y.copy_(x), 20)
        ceilings['dram_copy_gbs'] = 2 * x.numel() * 4 / seconds / 1e9
        del x, y
        torch.cuda.empty_cache()
        result['ceilings'] = ceilings
        print('Ceilings:', json.dumps(ceilings), flush=True)

        # ---------------- 2. work per component ----------------
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        config = current['arguments']
        from f2g_pose.estimator import PoseEstimator
        from f2g_pose.data import PoseDataset
        from f2g_pose.transformer import MoeMlp
        from f2g_moe_sparse import SparseMoeContext
        estimator = PoseEstimator(config['checkpoint'], radio_repository=config['radio_repository'],
                                  radio_checkpoint=config['radio_checkpoint'], device='cuda:0', seed=0)
        dataset = PoseDataset(config['data_root'], records, seed=0, image_size=estimator.config['image_size'])
        items = [dataset[i] for i in range(len(records))]
        if any('error' in item for item in items):
            raise ValueError('Invalid observations')
        check_preflight_identity(args.preflight, current, records, items)
        plan = frame_batches(records, CAPACITY)
        uploads = [[torch.from_numpy(np.stack([getattr(items[i]['observation'], k) for i in idx])).to(device) for k in KEYS]
                   for idx in plan]
        model, base = estimator.model, estimator.model.base_model
        moe_modules = [m for m in base.encoder.modules() if isinstance(m, MoeMlp)]

        def run():
            with torch.inference_mode():
                for tensors in uploads:
                    model(*tensors, return_shape=False)
            torch.cuda.synchronize(device)

        def collect(installs, context=None):
            from contextlib import nullcontext
            # Enter the MoE context first so the counting wrappers sit on top of its adapters.
            with (context or nullcontext()), Instrument(flops=True) as inst:
                for obj, name, label in installs:
                    inst.wrap(obj, name, label)
                run()
                return inst.stats

        def merge(stats, prefix):
            keys = [k for k in stats if k.startswith(prefix)]
            return {f: sum(stats[k][f] for k in keys) for f in ('calls', 'flops', 'input_bytes', 'output_bytes')}

        print('Counting FLOPs (PyTorch FP32 model, original MoE)...', flush=True)
        whole = collect([(model, 'forward', 'model')])
        parts = collect([(base.radio_encoder, 'forward_intermediates', 'radio'), (base.grouper, 'forward', 'dgcnn')]
                        + [(m, 'forward', f'moe{i}') for i, m in enumerate(moe_modules)])
        encoder = collect([(base.encoder, 'forward', 'encoder')])
        print('Counting FLOPs with sparse top-2 MoE...', flush=True)
        sparse = collect([(m, 'forward', f'moe{i}') for i, m in enumerate(moe_modules)],
                         SparseMoeContext([(f'moe{i}', m) for i, m in enumerate(moe_modules)]))

        def params(module):
            return sum(p.numel() * p.element_size() for p in module.parameters())
        moe_params = sum(params(m) for m in moe_modules)
        moe = merge(parts, 'moe')
        components = dict(
            radio=dict(**parts['radio'], param_bytes_per_call=params(base.radio_encoder)),
            dgcnn=dict(**parts['dgcnn'], param_bytes_per_call=params(base.grouper)),
            moe_dense=dict(**moe, param_bytes_per_call=moe_params),
            moe_sparse=dict(**merge(sparse, 'moe'), param_bytes_per_call=moe_params),
            transformer_excl_moe=dict(calls=encoder['encoder']['calls'],
                                      flops=encoder['encoder']['flops'] - moe['flops'],
                                      input_bytes=encoder['encoder']['input_bytes'], output_bytes=encoder['encoder']['output_bytes'],
                                      param_bytes_per_call=params(base.encoder) - moe_params),
            model=dict(**whole['model'], param_bytes_per_call=params(model)))
        objects, frames = len(records), len(plan)
        for c in components.values():
            c['flops_per_object'] = c['flops'] / objects
            c['activation_bytes_per_object'] = (c['input_bytes'] + c['output_bytes']) / objects
        result.update(objects=objects, frames=frames, objects_per_frame=objects / frames,
                      moe_blocks=len(moe_modules), components=components,
                      flop_note='FlopCounterMode counts matmul/conv/bmm/attention only; parameters FP32 as loaded')
        for name, c in components.items():
            print(f"{name:22} {c['flops_per_object'] / 1e9:9.2f} GFLOP/object  params {c['param_bytes_per_call'] / 2**20:8.1f} MiB  "
                  f"boundary act {c['activation_bytes_per_object'] / 2**20:7.2f} MiB/object", flush=True)
        result['status'] = 'COMPLETE'
    except Exception as exc:
        result.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'roofline_inputs.json', result)


if __name__ == '__main__':
    main()
