"""Two diagnostic probes (not reportable end-to-end timing).

A. FP16 roof: why did TensorRT RADIO (~45 TFLOP/s) exceed the measured cuBLAS FP16 GEMM (36.1)?
   cuBLAS FP16 GEMM with FP32 accumulation (PyTorch default) vs FP16 accumulation (if this
   PyTorch exposes torch.backends.cuda.matmul.allow_fp16_accumulation), at square sizes and at
   RADIO's GEMM shapes, as short bursts and sustained runs, with SM clocks sampled by nvidia-smi.
B. CUDA Graphs on the final configuration (mixed RADIO engine, whole-frame batch, dense batched
   MoE): per batch size present (4/5/6 objects), eager vs graph replay for
   'post'  = everything after RADIO (RADIO outputs fed from a static buffer), and
   'full'  = whole model including the TensorRT RADIO call.
   Correctness: replay must match eager on the captured frame AND on a different frame copied
   into the static inputs (catches host values baked into the graph). Capture failures are
   recorded, not hidden.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import threading
import time
import traceback

import numpy as np
from check_f2g_radio_batch import check_preflight_identity, load_arrays
from f2g_frame_batches import frame_batches, strict_comparison
from run_f2g_batch_preflight import validate_inputs, predict_batches, write

KEYS = ('points', 'rgb', 'rows', 'columns')
CAPACITY = 8


class ClockSampler:
    """SM clock (MHz) via nvidia-smi every ~0.25 s; power is not used (telemetry unreliable here)."""
    def __init__(self):
        self.samples, self.stop, self.thread = [], threading.Event(), None

    def _run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(['nvidia-smi', '--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu',
                                      '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
                sm, smax, temp = (float(v) for v in out.stdout.strip().split(',')[:3])
                self.samples.append(dict(sm=sm, sm_max=smax, temp=temp))
            except Exception:
                pass
            self.stop.wait(0.25)

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def summary(self):
        if not self.samples:
            return None
        sm = [s['sm'] for s in self.samples]
        return dict(n=len(sm), sm_min=min(sm), sm_median=statistics.median(sm), sm_max_seen=max(sm),
                    sm_max_rated=self.samples[0]['sm_max'], temp_max=max(s['temp'] for s in self.samples))


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'preflight', 'precision-run', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--reps', type=int, default=50)
    parser.add_argument('--skip-roof', action='store_true', help='Skip part A (FP16 roof)')
    parser.add_argument('--no-capture-fix', action='store_true',
                        help='Keep upstream index_points (CPU arange + host-to-device copy; blocks capture)')
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING', scope='Diagnostic probes: FP16 roof and CUDA Graph feasibility')
    lines, torch = [], None

    def say(text=''):
        lines.append(text)
        print(text, flush=True)

    try:
        for name in (Path(__file__).name, 'f2g_moe_batched.py', 'f2g_radio_batch.py', 'f2g_capture_safe.py'):
            shutil.copy2(Path(__file__).with_name(name), output / name)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device('cuda:0')

        def sync():
            torch.cuda.synchronize(device)

        def ms(fn, reps):
            sync()
            start = time.perf_counter()
            for _ in range(reps):
                fn()
            sync()
            return (time.perf_counter() - start) * 1e3 / reps

        # ---------------- A. FP16 roof ----------------
        flag = getattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation', None)
        modes = [] if args.skip_roof else ['fp32_accumulate'] + (['fp16_accumulate'] if flag is not None else [])
        summary['fp16_accumulation_flag_available'] = flag is not None
        shapes = dict(square_4096=(4096, 4096, 4096), square_8192=(8192, 8192, 8192),
                      radio_qkv=(2217, 1024, 3072), radio_mlp_up=(2217, 1024, 4096), radio_mlp_down=(2217, 4096, 1024))
        roof = {}
        for mode in modes:
            if flag is not None:
                torch.backends.cuda.matmul.allow_fp16_accumulation = (mode == 'fp16_accumulate')
            for label, (m, k, n) in shapes.items():
                a = torch.randn(m, k, device=device, dtype=torch.float16)
                b = torch.randn(k, n, device=device, dtype=torch.float16)
                for _ in range(5):
                    a @ b
                flops = 2 * m * k * n
                sync()
                time.sleep(2.0)  # let clocks recover before the burst
                burst = flops / (ms(lambda: a @ b, 5) * 1e-3) / 1e12
                with ClockSampler() as clocks:
                    seconds_target = 6.0
                    reps = max(10, int(seconds_target / max(flops / 30e12, 1e-5)))
                    sustained = flops / (ms(lambda: a @ b, reps) * 1e-3) / 1e12
                roof[f'{mode}/{label}'] = dict(burst_tflops=burst, sustained_tflops=sustained, reps=reps, clocks=clocks.summary())
                say(f"A {mode:16} {label:15} burst {burst:6.1f}  sustained {sustained:6.1f} TFLOP/s  "
                    f"SM clock {clocks.summary()}")
                del a, b
        if flag is not None:
            torch.backends.cuda.matmul.allow_fp16_accumulation = flag
        summary['fp16_roof'] = roof
        torch.cuda.empty_cache()

        # ---------------- B. CUDA Graphs ----------------
        import glob
        import re
        launches = []
        for path in glob.glob(str(root / 'third_party' / 'pointnet2_ops*' / '**' / '*.cu'), recursive=True):
            for number, text in enumerate(Path(path).read_text(errors='replace').splitlines(), 1):
                m = re.search(r'<<<([^>]*)>>>', text)
                if m:
                    launches.append(dict(file=Path(path).name, line=number, config=m[1].strip(),
                                         explicit_stream=len([a for a in m[1].split(',') if a.strip()]) >= 4))
        summary['pointnet2_kernel_launches'] = launches
        say(f"B PointNet++ kernel launches: {len(launches)}, with explicit stream argument: "
            f"{sum(l['explicit_stream'] for l in launches)}" + ('' if launches else ' (sources not found under third_party)'))
        for l in launches:
            if not l['explicit_stream']:
                say(f"  default-stream launch (blocks capture): {l['file']}:{l['line']} <<<{l['config']}>>>")
        from contextlib import nullcontext
        from f2g_capture_safe import capture_safe_index_points
        fix = nullcontext() if args.no_capture_fix else capture_safe_index_points()
        summary['capture_fix'] = None if args.no_capture_fix else 'index_points on device (f2g_capture_safe.py)'
        fix.__enter__()
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        from f2g_radio_precision import checked_precision_engine
        from f2g_radio_batch import batch_radio_context
        engine, _ = checked_precision_engine(args.precision_run / 'builds' / 'build-mixed' / 'build_status.json')
        reference = load_arrays(args.precision_run / 'predict' / f'mixed-capacity-{CAPACITY}.npz')
        config = current['arguments']
        from f2g_pose.estimator import PoseEstimator
        from f2g_pose.data import PoseDataset
        from f2g_pose.transformer import MoeMlp
        from f2g_moe_batched import BatchedMoeContext
        estimator = PoseEstimator(config['checkpoint'], radio_repository=config['radio_repository'],
                                  radio_checkpoint=config['radio_checkpoint'], device='cuda:0', seed=0)
        image_size = estimator.config['image_size']
        dataset = PoseDataset(config['data_root'], records, seed=0, image_size=image_size)
        items = [dataset[i] for i in range(len(records))]
        check_preflight_identity(args.preflight, current, records, items)
        plan = frame_batches(records, CAPACITY)
        radio = estimator.model.base_model.radio_encoder
        modules = [(n, m) for n, m in estimator.model.base_model.encoder.named_modules() if isinstance(m, MoeMlp)]
        uploads = [[torch.from_numpy(np.stack([getattr(items[i]['observation'], k) for i in idx])).to(device) for k in KEYS]
                   for idx in plan]
        sizes = sorted({len(idx) for idx in plan})
        frames_by_size = {s: [f for f, idx in enumerate(plan) if len(idx) == s] for s in sizes}
        model = estimator.model
        results, failed = {}, False
        with batch_radio_context(radio, engine, device, image_size, torch), BatchedMoeContext(modules):
            predictions = predict_batches(estimator, items, plan, torch)
            gate = strict_comparison(reference, predictions)
            say(f"B gate{'' if args.no_capture_fix else ' (with capture-safe index_points)'}: mixed engine + dense MoE "
                f"reproduce mixed-capacity-{CAPACITY}.npz: {'PASS' if gate['passed'] else 'FAIL'}")
            if not gate['passed']:
                raise AssertionError('Final configuration does not reproduce its saved predictions')
            patched = radio.forward_intermediates
            # RADIO outputs per frame (for 'post' mode), from the real engine
            radio_outs = {}

            def grab(x, *a, **kw):
                out = patched(x, *a, **kw)
                grab.last = [o.clone() for o in out[1]]
                return out
            radio.forward_intermediates = grab
            with torch.inference_mode():
                for s in sizes:
                    for f in frames_by_size[s][:2]:
                        model(*uploads[f], return_shape=False)
                        radio_outs[f] = grab.last
            radio.forward_intermediates = patched
            sync()

            def outputs(ret):
                return [ret[i].float().clone() for i in (2, 3, 4)]

            def same(a, b):
                return all(torch.allclose(x, y, rtol=1e-4, atol=1e-5) for x, y in zip(a, b)), \
                    max(float((x - y).abs().max()) for x, y in zip(a, b))

            for mode in ('post', 'full'):
                for s in sizes:
                    if failed:  # a failed capture can leave the allocator unusable: stop cleanly
                        break
                    key = f'{mode}/batch{s}'
                    first = frames_by_size[s][0]
                    second = frames_by_size[s][1] if len(frames_by_size[s]) > 1 else None
                    static_in = [t.clone() for t in uploads[first]]
                    static_feat = [o.clone() for o in radio_outs[first]]
                    if mode == 'post':
                        radio.forward_intermediates = (lambda x, indices=None, intermediates_only=False, **kw:
                                                       static_feat if intermediates_only else (None, static_feat))
                    try:
                        with torch.inference_mode():
                            eager_first = outputs(model(*static_in, return_shape=False))
                            eager_ms = ms(lambda: model(*static_in, return_shape=False), args.reps)
                            if second is not None:  # eager reference for the second frame
                                if mode == 'post':
                                    saved = [o.clone() for o in static_feat]
                                    for o, n in zip(static_feat, radio_outs[second]):
                                        o.copy_(n)
                                eager_second = outputs(model(*uploads[second], return_shape=False))
                                if mode == 'post':
                                    for o, n in zip(static_feat, saved):
                                        o.copy_(n)
                            side = torch.cuda.Stream(device)
                            side.wait_stream(torch.cuda.current_stream(device))
                            with torch.cuda.stream(side):
                                for _ in range(3):
                                    model(*static_in, return_shape=False)
                            torch.cuda.current_stream(device).wait_stream(side)
                            sync()
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                static_out = model(*static_in, return_shape=False)
                            graph.replay()
                            sync()
                            ok_first, diff_first = same(outputs(static_out), eager_first)
                            graph_ms = ms(graph.replay, args.reps)
                            ok_second, diff_second = None, None
                            if second is not None:
                                for t, n in zip(static_in, uploads[second]):
                                    t.copy_(n)
                                if mode == 'post':
                                    for o, n in zip(static_feat, radio_outs[second]):
                                        o.copy_(n)
                                graph.replay()
                                sync()
                                ok_second, diff_second = same(outputs(static_out), eager_second)
                        results[key] = dict(status='CAPTURED', eager_ms=eager_ms, graph_ms=graph_ms,
                                            speedup=eager_ms / graph_ms, saved_ms=eager_ms - graph_ms,
                                            same_frame_match=ok_first, same_frame_max_diff=diff_first,
                                            other_frame_match=ok_second, other_frame_max_diff=diff_second)
                        say(f"B {key:12} eager {eager_ms:6.2f} ms  graph {graph_ms:6.2f} ms  x{eager_ms / graph_ms:.3f}  "
                            f"match: same frame {ok_first} ({diff_first:.1e}), other frame {ok_second}"
                            + (f' ({diff_second:.1e})' if diff_second is not None else ''))
                        del graph, static_out
                    except Exception as exc:
                        results[key] = dict(status='CAPTURE_FAILED', error=repr(exc)[:2000])
                        say(f"B {key:12} capture FAILED: {repr(exc)[:300]}")
                        failed = True
                    finally:
                        radio.forward_intermediates = patched
                    torch.cuda.empty_cache()
        fix.__exit__(None, None, None)
        summary['graphs'] = results
        summary['frames_by_size'] = {str(k): len(v) for k, v in frames_by_size.items()}
        summary['status'] = 'COMPLETE'
    except Exception as exc:
        summary.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)
        (output / 'summary.txt').write_text('\n'.join(lines + [f"Status: {summary['status']}"]) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
