"""Find host synchronizations that block CUDA Graph capture (diagnostic, eager mode only, no capture).

Final configuration (mixed RADIO engine, whole-frame batch, dense batched MoE). One eager forward
per mode with torch.cuda.set_sync_debug_mode('warn'); every synchronizing call is recorded with the
innermost F2G-Pose / adapter source line that triggered it.
  post = after RADIO (RADIO outputs from a static buffer)   full = whole model incl. TensorRT RADIO
The graphs probe (graphs-roof-20261210-151338-421771036) failed at its first capture for this reason.
"""
from argparse import ArgumentParser
import collections
import json
from pathlib import Path
import shutil
import traceback
import warnings

import numpy as np
from check_f2g_radio_batch import check_preflight_identity
from f2g_frame_batches import frame_batches
from run_f2g_batch_preflight import validate_inputs, write

KEYS = ('points', 'rgb', 'rows', 'columns')
OWN = ('f2g_pose', 'f2g_moe_batched', 'f2g_radio_batch', 'f2g_radio_trt', 'pointnet2', 'radio')


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('root', 'baseline', 'combined-reference', 'preflight', 'precision-run', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='STARTING')
    lines = []

    def say(text=''):
        lines.append(text)
        print(text, flush=True)

    try:
        shutil.copy2(__file__, output / Path(__file__).name)
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device('cuda:0')
        current, records = validate_inputs(root, args.baseline.resolve(), args.combined_reference.resolve(), output, torch)
        from f2g_radio_precision import checked_precision_engine
        from f2g_radio_batch import batch_radio_context
        engine, _ = checked_precision_engine(args.precision_run / 'builds' / 'build-mixed' / 'build_status.json')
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
        plan = frame_batches(records, 8)
        frame = next(f for f, idx in enumerate(plan) if len(idx) == 5)
        inputs = [torch.from_numpy(np.stack([getattr(items[i]['observation'], k) for i in plan[frame]])).to(device) for k in KEYS]
        radio = estimator.model.base_model.radio_encoder
        modules = [(n, m) for n, m in estimator.model.base_model.encoder.named_modules() if isinstance(m, MoeMlp)]
        model = estimator.model
        report = {}
        with batch_radio_context(radio, engine, device, image_size, torch), BatchedMoeContext(modules):
            patched = radio.forward_intermediates
            for mode in ('post', 'full'):
                sites = collections.Counter()
                examples = {}
                if mode == 'post':
                    with torch.inference_mode():  # one real pass to obtain static RADIO outputs
                        holder = {}

                        def grab(x, *a, **kw):
                            out = patched(x, *a, **kw)
                            holder['feats'] = [o.clone() for o in out[1]]
                            return out
                        radio.forward_intermediates = grab
                        model(*inputs, return_shape=False)
                        torch.cuda.synchronize(device)
                    static = holder['feats']
                    radio.forward_intermediates = (lambda x, indices=None, intermediates_only=False, **kw:
                                                   static if intermediates_only else (None, static))
                else:
                    radio.forward_intermediates = patched
                stacks = []
                with warnings.catch_warnings():  # not record=True: showwarning must run to capture the stack
                    warnings.simplefilter('always')
                    original_show = warnings.showwarning

                    def keep(message, category, filename, lineno, file=None, line=None):
                        stacks.append((str(message), traceback.extract_stack()))
                    warnings.showwarning = keep
                    torch.cuda.set_sync_debug_mode('warn')
                    try:
                        with torch.inference_mode():
                            model(*inputs, return_shape=False)
                    finally:
                        torch.cuda.set_sync_debug_mode('default')
                        warnings.showwarning = original_show
                        radio.forward_intermediates = patched
                    torch.cuda.synchronize(device)
                for message, stack in stacks:
                    if 'synchroniz' not in message.lower():
                        continue
                    own = [f for f in stack if any(k in f.filename for k in OWN)]
                    site = f'{own[-1].filename.split("site-packages/")[-1]}:{own[-1].lineno} {own[-1].line}' if own else 'unknown site'
                    sites[site] += 1
                    examples.setdefault(site, message[:200])
                report[mode] = dict(total=sum(sites.values()), sites=[dict(site=s, count=c, message=examples[s])
                                                                      for s, c in sites.most_common()])
                say(f'{mode}: {sum(sites.values())} synchronizing calls at {len(sites)} source lines')
                for s, c in sites.most_common(25):
                    say(f'  {c:4d}x  {s}')
        summary.update(status='COMPLETE', batch_size=5, frame=frame, report=report)
    except Exception as exc:
        summary.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(output / 'summary.json', summary)
        (output / 'summary.txt').write_text('\n'.join(lines + [f"Status: {summary['status']}"]) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
