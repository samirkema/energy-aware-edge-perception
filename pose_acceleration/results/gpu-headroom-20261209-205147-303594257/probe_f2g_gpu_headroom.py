"""Feasibility probes for the camera-ready (diagnostic, not a reportable end-to-end benchmark).

Final configuration without prefetch: mixed FP16 RADIO engine, whole-frame batching (capacity 8).
P0  gate: the mixed engine + dense batched MoE reproduce the saved O1 predictions exactly;
    captures real MoE block inputs and RADIO inputs during that pass.
P1  sparse top-2 MoE vs dense batched MoE on the captured real inputs: max difference,
    ms per frame (8 blocks), and an ideal floor (balanced, no dispatch cost).
P2  whole model per frame with dense vs sparse MoE (ABAB rounds); sparse predictions saved.
P3  CUDA streams: (a) TensorRT on a non-default stream; (b) software pipeline that overlaps
    RADIO of frame i+1 (stream A, second execution context) with the rest of frame i (stream B).
P4  roofline: RADIO's achieved TFLOP/s (analytic ViT-L FLOPs) vs a cuBLAS FP16 GEMM at its shapes.
Timing: wall clock around synchronized loops; one GPU job at a time; AC power.
"""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
import shutil
import statistics
import time
import traceback

import numpy as np
from check_f2g_radio_batch import check_preflight_identity, load_arrays
from f2g_frame_batches import frame_batches, strict_comparison
from run_f2g_batch_preflight import validate_inputs, predict_batches, write

KEYS = ('points', 'rgb', 'rows', 'columns')
CAPACITY = 8
VIT_L = dict(depth=24, width=1024, mlp=4096, patch=16)


def vit_flops(tokens, depth, width, mlp, **_):
    """Multiply-adds x2 per crop: QKV+proj (4 d^2), MLP (2 d mlp) per token, attention 2 N^2 d."""
    return 2 * depth * (tokens * (4 * width * width + 2 * width * mlp) + 2 * tokens * tokens * width)


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'preflight', 'precision-run', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=4, help='ABAB rounds for P2/P3a')
    parser.add_argument('--micro-reps', type=int, default=20, help='repetitions of all captured MoE inputs in P1')
    parser.add_argument('--overlap-frames', type=int, default=8)
    parser.add_argument('--overlap-reps', type=int, default=10)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', scope='Diagnostic feasibility probes; not end-to-end camera-rate or ablation timing')
    lines, torch = [], None

    def say(text=''):
        lines.append(text)
        print(text, flush=True)

    try:
        for name in (Path(__file__).name, 'f2g_moe_sparse.py', 'f2g_moe_batched.py', 'f2g_radio_batch.py', 'f2g_radio_precision.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        from f2g_radio_precision import checked_precision_engine
        from f2g_radio_batch import batch_radio_context, BatchRadioRunner
        engine, _ = checked_precision_engine(args.precision_run / 'builds' / 'build-mixed' / 'build_status.json')
        reference = load_arrays(args.precision_run / 'predict' / f'mixed-capacity-{CAPACITY}.npz')
        current.update(variant='gpu_headroom_probes', engine=str(engine))
        write(output / 'provenance.json', current)
        config = current['arguments']
        from f2g_pose.estimator import PoseEstimator
        from f2g_pose.data import PoseDataset
        from f2g_pose.transformer import MoeMlp
        from f2g_moe_batched import BatchedExperts, BatchedMoeContext
        from f2g_moe_sparse import SparseExperts, SparseMoeContext
        print('Loading F2G and preparing the 186 observations (untimed)...', flush=True)
        estimator = PoseEstimator(config['checkpoint'], radio_repository=config['radio_repository'],
                                  radio_checkpoint=config['radio_checkpoint'], device='cuda:0', seed=0)
        device, image_size = estimator.device, estimator.config['image_size']
        dataset = PoseDataset(config['data_root'], records, seed=0, image_size=image_size)
        items = [dataset[i] for i in range(len(records))]
        if any('error' in item for item in items):
            raise ValueError('Invalid observations')
        check_preflight_identity(args.preflight, current, records, items)
        plan = frame_batches(records, CAPACITY)
        radio = estimator.model.base_model.radio_encoder
        modules = [(n, m) for n, m in estimator.model.base_model.encoder.named_modules() if isinstance(m, MoeMlp)]
        if len(modules) != 8:
            raise ValueError('Expected eight MoE blocks')
        uploads = [[torch.from_numpy(np.stack([getattr(items[i]['observation'], k) for i in idx])).to(device) for k in KEYS]
                   for idx in plan]

        def sync():
            torch.cuda.synchronize(device)

        def per_frame_ms(fn, reps=1):
            sync()
            start = time.perf_counter()
            for _ in range(reps):
                fn()
            sync()
            return (time.perf_counter() - start) * 1e3 / reps

        with batch_radio_context(radio, engine, device, image_size, torch):
            # ---------------- P0: reproduction gate + capture ----------------
            moe_inputs = {name: [] for name, _ in modules}
            hooks = [m.register_forward_pre_hook(lambda mod, inp, name=name: moe_inputs[name].append(inp[0].clone()))
                     for name, m in modules]
            patched = radio.forward_intermediates
            radio_in, radio_out = [], []

            def capture(x, *a, **kw):
                result = patched(x, *a, **kw)
                if len(radio_in) < args.overlap_frames:
                    radio_in.append(x.clone())
                    radio_out.append([o.clone() for o in result[1]])
                return result
            radio.forward_intermediates = capture
            try:
                with BatchedMoeContext(modules):
                    predictions = predict_batches(estimator, items, plan, torch)
            finally:
                radio.forward_intermediates = patched
                for h in hooks:
                    h.remove()
            p0 = strict_comparison(reference, predictions)
            summary['P0_reproduction'] = p0
            say(f"P0 mixed engine + dense MoE reproduces mixed-capacity-{CAPACITY}.npz: {'PASS' if p0['passed'] else 'FAIL'}")
            if not p0['passed']:
                raise AssertionError('Mixed final configuration does not reproduce its saved predictions; no probes run')
            frames = len(plan)

            # ---------------- P1: sparse vs dense MoE on real inputs ----------------
            dense = {name: BatchedExperts(m) for name, m in modules}
            sparse = {name: SparseExperts(m) for name, m in modules}
            worst, close, loads = 0.0, True, []
            with torch.inference_mode():
                for name, _ in modules:
                    for x in moe_inputs[name]:
                        a, b = dense[name](x), sparse[name](x)
                        worst = max(worst, float((a - b).abs().max()))
                        close &= bool(torch.allclose(a, b, rtol=1e-4, atol=1e-5))
                        _, idx = sparse[name].route(x)
                        counts = torch.bincount(idx.reshape(-1), minlength=8).float()
                        loads.append(float(counts.max() / counts.mean()))
                calls = [(name, x) for name, _ in modules for x in moe_inputs[name]]
                k, experts = sparse[modules[0][0]].top_k, sparse[modules[0][0]].expert_count
                w1, w2 = dense[modules[0][0]].w1, dense[modules[0][0]].w2

                def floor_one(x):  # balanced routing, no gate/dispatch: compute floor of sparse execution
                    rows = math.ceil(x.shape[0] * x.shape[1] * k / experts)
                    flat = x.reshape(-1, x.shape[-1])[:rows].unsqueeze(0).expand(experts, -1, -1)
                    torch.bmm(torch.nn.functional.gelu(torch.bmm(flat, w1)), w2)
                timings = {'dense': [], 'sparse': [], 'floor': []}
                for _ in range(2):  # warm-up
                    for name, x in calls:
                        dense[name](x); sparse[name](x); floor_one(x)
                for rep in range(args.micro_reps):
                    for variant in (('dense', 'sparse', 'floor') if rep % 2 == 0 else ('floor', 'sparse', 'dense')):
                        if variant == 'floor':
                            fn = lambda: [floor_one(x) for _, x in calls]
                        else:
                            table = dense if variant == 'dense' else sparse
                            fn = lambda table=table: [table[name](x) for name, x in calls]
                        timings[variant].append(per_frame_ms(fn) / frames)
            p1 = {v: statistics.median(t) for v, t in timings.items()}
            summary['P1_moe'] = dict(ms_per_frame_median=p1, ms_per_frame_all=timings, max_abs_difference=worst,
                                     allclose_rtol1e4_atol1e5=close, tokens_per_block=[int(x.shape[0] * x.shape[1]) for x in moe_inputs[modules[0][0]]],
                                     load_max_over_mean=dict(median=statistics.median(loads), max=max(loads)))
            say(f"P1 MoE, 8 blocks, ms/frame (median of {args.micro_reps}): dense {p1['dense']:.2f}, sparse {p1['sparse']:.2f}, "
                f"floor {p1['floor']:.2f}; sparse saves {p1['dense'] - p1['sparse']:.2f} ms; max |diff| {worst:.2e}, "
                f"allclose {'PASS' if close else 'FAIL'}; expert load max/mean median {statistics.median(loads):.2f}")
            del dense, sparse, moe_inputs, calls

            # ---------------- P2: whole model, dense vs sparse MoE ----------------
            def sweep():
                with torch.inference_mode():
                    for tensors in uploads:
                        ret = estimator.model(*tensors, return_shape=False)
                        ret[2].float().cpu()  # per-frame host read, as in decoding
            model_ms = {'dense': [], 'sparse': []}
            for rnd in range(args.rounds):
                for variant in (('dense', 'sparse') if rnd % 2 == 0 else ('sparse', 'dense')):
                    with (BatchedMoeContext if variant == 'dense' else SparseMoeContext)(modules):
                        sweep()  # warm-up sweep
                        model_ms[variant].append(per_frame_ms(sweep) / frames)
            with SparseMoeContext(modules):
                sparse_predictions = predict_batches(estimator, items, plan, torch)
            np.savez_compressed(output / 'predictions-sparse-moe.npz', **sparse_predictions)
            p2 = {v: statistics.median(t) for v, t in model_ms.items()}
            p2_check = strict_comparison(reference, sparse_predictions)
            summary['P2_model'] = dict(ms_per_frame_median=p2, ms_per_frame_all=model_ms,
                                       speedup=p2['dense'] / p2['sparse'], vs_saved_dense=p2_check)
            say(f"P2 model per frame (no prefetch): dense {p2['dense']:.2f} ms, sparse {p2['sparse']:.2f} ms, "
                f"x{p2['dense'] / p2['sparse']:.3f}; sparse predictions strict vs dense: "
                f"{'identical within rtol 1e-4' if p2_check['passed'] else 'DIFFER (evaluate AUC50)'}")

            # ---------------- P3a: TensorRT on a non-default stream ----------------
            side = torch.cuda.Stream(device)

            def sweep_side():
                with torch.cuda.stream(side):
                    sweep()
            stream_ms = {'default': [], 'side': []}
            with BatchedMoeContext(modules):
                for rnd in range(args.rounds):
                    for variant in (('default', 'side') if rnd % 2 == 0 else ('side', 'default')):
                        fn = sweep if variant == 'default' else sweep_side
                        fn()
                        stream_ms[variant].append(per_frame_ms(fn) / frames)
                with torch.cuda.stream(side):
                    side_predictions = predict_batches(estimator, items, plan, torch)
            p3a = {v: statistics.median(t) for v, t in stream_ms.items()}
            p3a_check = strict_comparison(reference, side_predictions)
            summary['P3a_stream'] = dict(ms_per_frame_median=p3a, ms_per_frame_all=stream_ms, side_vs_saved=p3a_check)
            say(f"P3a model per frame: default stream {p3a['default']:.2f} ms, side stream {p3a['side']:.2f} ms; "
                f"predictions {'identical' if p3a_check['passed'] else 'DIFFER'}")

            # ---------------- P3b: overlap RADIO(i+1) with the rest of frame i ----------------
            count = len(radio_in)
            sub = uploads[:count]
            runner = BatchRadioRunner(engine, device, image_size)  # second execution context for stream A
            stream_a, stream_b = torch.cuda.Stream(device), torch.cuda.Stream(device)
            feeding = {'outs': None}

            def stub(x, indices=None, intermediates_only=False, **kw):
                return feeding['outs'] if intermediates_only else (None, feeding['outs'])

            def run_radio(i):
                return runner.forward_intermediates(radio_in[i], indices=[8, 16, 23], intermediates_only=True)

            def radio_only():
                with torch.cuda.stream(stream_a):
                    for i in range(count):
                        run_radio(i)

            def post_only():
                with torch.cuda.stream(stream_b), torch.inference_mode():
                    for i in range(count):
                        feeding['outs'] = radio_out[i]
                        estimator.model(*sub[i], return_shape=False)

            def serial():
                results = []
                with torch.cuda.stream(stream_b), torch.inference_mode():
                    for i in range(count):
                        feeding['outs'] = run_radio(i)
                        results.append(estimator.model(*sub[i], return_shape=False)[2])
                return results

            def overlapped():
                results, ready = [], [torch.cuda.Event() for _ in range(count)]
                outs = [None] * count
                with torch.inference_mode():
                    with torch.cuda.stream(stream_a):
                        outs[0] = run_radio(0)
                        ready[0].record(stream_a)
                    for i in range(count):
                        if i + 1 < count:  # enqueue the next frame's backbone before this frame's rest
                            with torch.cuda.stream(stream_a):
                                outs[i + 1] = run_radio(i + 1)
                                ready[i + 1].record(stream_a)
                        with torch.cuda.stream(stream_b):
                            stream_b.wait_event(ready[i])
                            for o in outs[i]:
                                o.record_stream(stream_b)
                            feeding['outs'] = outs[i]
                            results.append(estimator.model(*sub[i], return_shape=False)[2])
                return results

            with BatchedMoeContext(modules):
                radio.forward_intermediates = stub
                try:
                    for fn in (radio_only, post_only, serial, overlapped):
                        fn()  # warm-up
                    sync()
                    same = all(torch.allclose(a, b, rtol=1e-4, atol=1e-5) for a, b in zip(serial(), overlapped()))
                    sync()
                    overlap_ms = {k: [] for k in ('radio', 'rest', 'serial', 'overlap')}
                    for rnd in range(args.overlap_reps):
                        order = [('radio', radio_only), ('rest', post_only), ('serial', serial), ('overlap', overlapped)]
                        for key, fn in (order if rnd % 2 == 0 else order[::-1]):
                            overlap_ms[key].append(per_frame_ms(fn) / count)
                finally:
                    radio.forward_intermediates = patched
            runner.bindings = None
            runner.context = runner.engine = runner.runtime = None
            p3b = {k: statistics.median(v) for k, v in overlap_ms.items()}
            summary['P3b_overlap'] = dict(ms_per_frame_median=p3b, ms_per_frame_all=overlap_ms, frames=count,
                                          overlap_matches_serial=same, speedup=p3b['serial'] / p3b['overlap'],
                                          ideal_ms=max(p3b['radio'], p3b['rest']))
            say(f"P3b per frame ({count} frames): RADIO {p3b['radio']:.2f}, rest {p3b['rest']:.2f}, serial {p3b['serial']:.2f}, "
                f"overlapped {p3b['overlap']:.2f} ms (x{p3b['serial'] / p3b['overlap']:.3f}; ideal {max(p3b['radio'], p3b['rest']):.2f}); "
                f"outputs {'match' if same else 'DIFFER'}")

        # ---------------- P4: roofline ----------------
        crops = statistics.mean(len(idx) for idx in plan)
        tokens = (image_size // VIT_L['patch']) ** 2
        flops_frame = vit_flops(tokens, **VIT_L) * crops
        achieved = flops_frame / (p3b['radio'] * 1e-3) / 1e12
        m = int(round(crops * tokens))
        gemm = {}
        for label, (kdim, ndim) in (('qkv', (1024, 3072)), ('mlp_up', (1024, 4096)), ('mlp_down', (4096, 1024))):
            a = torch.randn(m, kdim, device=device, dtype=torch.float16)
            b = torch.randn(kdim, ndim, device=device, dtype=torch.float16)
            for _ in range(10):
                a @ b
            ms = per_frame_ms(lambda: a @ b, reps=200)
            gemm[label] = 2 * m * kdim * ndim / (ms * 1e-3) / 1e12
        summary['P4_roofline'] = dict(patch_tokens_per_crop=tokens, crops_per_frame=crops,
                                      radio_flops_per_frame=flops_frame, radio_tflops_achieved=achieved,
                                      cublas_fp16_gemm_tflops=gemm,
                                      note='Analytic ViT-L FLOPs from patch tokens only (class/register tokens ignored): a slight underestimate')
        say(f"P4 RADIO achieves ~{achieved:.1f} TFLOP/s (analytic, {crops:.2f} crops x {tokens} tokens); cuBLAS FP16 GEMM at its shapes: "
            + ', '.join(f'{k} {v:.1f}' for k, v in gemm.items()) + ' TFLOP/s')
        summary['status'] = 'COMPLETE'
    except Exception as exc:
        summary.update(status='OOM' if torch is not None and isinstance(exc, torch.OutOfMemoryError) else 'FAILED',
                       error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)
        (output / 'summary.txt').write_text('\n'.join(lines + [f"Status: {summary['status']}"]) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
