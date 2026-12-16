"""Correctness-gated A1 energy experiment; original RADIO, FP32, batch one."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import statistics
import sys

from f2g_energy import Recorder, clocks, raw_time, summarize


def energy_compare(estimator, predict, args, output, torch, np, nv, handle, gpu, count, rounds):
    from f2g_pose.transformer import MoeMlp
    from f2g_moe_batched import BatchedMoeContext
    from profile_f2g_original import digest, stats, write_csv, write_json
    modules = [(name, m) for name, m in estimator.model.base_model.encoder.named_modules() if isinstance(m, MoeMlp)]
    ceiling = min(500.0, gpu['power_limit_W'] * 1.5) if gpu['power_limit_W'] else 500.0
    config = dict(gpu=gpu, rounds=rounds, objects_per_pass=count, warmup_min_s=10,
                  sampling_period_s=.1, power_ceiling_W=ceiling,
                  method='Trapezoidal nvmlDeviceGetPowerUsage integration on CLOCK_MONOTONIC_RAW; '
                         'linear interpolation to synchronized inference boundaries. Counter cross-check uses identical boundaries.',
                  sensor='On Ampere except GA100 and newer, power API reports a one-second average. '
                         '100 ms polling does not imply 100 ms sensor resolution.',
                  sensor_reference='https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html',
                  workload='Repeated bundled ROPE object; full pose+shape, FP32, TF32 off, batch 1; '
                           'CPU prep, upload, inference and decode included. No TensorRT, no disk IO or packing in energy window.',
                  clock_reference='Internal checks only here; use Windows --run-script launcher for concurrent external evidence.',
                  script_hashes={name: digest(Path(__file__).with_name(name)) for name in
                                 ('run_f2g_moe_energy.py', 'f2g_energy.py', 'benchmark_f2g_moe.py',
                                  'f2g_moe_batched.py', 'profile_f2g_original.py', 'run_f2g_moe_energy.sh')})
    write_json(output / 'energy_config.json', config)
    passes = []
    seed = estimator.seed
    try:
        for index in range(rounds):
            order = ('original', 'batched') if index % 2 == 0 else ('batched', 'original')
            for variant in order:
                name = f'energy-{index+1:02d}-{variant}'
                context = BatchedMoeContext(modules) if variant == 'batched' else nullcontext()
                with context:
                    estimator.seed = seed
                    print(name + ': warming up for at least 10 seconds...', flush=True)
                    warm_until = raw_time() + 10
                    while raw_time() < warm_until:
                        predict()
                        torch.cuda.synchronize()
                    torch.cuda.synchronize()
                    rows = []
                    print(f'{name}: recording {count} objects...', flush=True)
                    with Recorder(nv, handle, output / (name + '-power.csv')) as recorder:
                        start = clocks()
                        for item in range(count):
                            before = clocks()
                            prediction = predict()
                            torch.cuda.synchronize()
                            after = clocks()
                            rows.append(dict(iteration=item, raw_ms=(after['raw'] - before['raw']) * 1000,
                                             perf_ms=(after['perf'] - before['perf']) * 1000))
                            del prediction
                        end = clocks()
                    report = summarize(recorder.rows, start, end, count, ceiling)
                    report.update(round=index + 1, variant=variant, latency=stats([r['raw_ms'] for r in rows]))
                    write_csv(output / (name + '-latency.csv'), rows)
                    write_json(output / (name + '.json'), report)
                    passes.append(report)
                    write_json(output / 'energy_passes.json', passes)
                    print(f"{name}: {report['status']}; diagnostic J/object={report['diagnostic_J_per_object']}; "
                          f"issues={report['issues']}", flush=True)
    finally:
        estimator.seed = seed
    issues = [f"round {p['round']} {p['variant']}: {issue}" for p in passes for issue in p['issues']]
    pairs = []
    for index in range(1, rounds + 1):
        pair = {p['variant']: p for p in passes if p['round'] == index}
        a, b = pair['original']['diagnostic_J_per_object'], pair['batched']['diagnostic_J_per_object']
        pairs.append(dict(round=index, diagnostic_original_to_batched_energy_ratio=a / b if a and b else None,
                          both_passes_agree=all(p['status'] == 'INTERNAL_AGREEMENT_ONLY' for p in pair.values())))
    baseline = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    # Preserve baseline flags rather than silently declaring the complete session valid.
    issues.extend('uninstrumented comparison: ' + issue for issue in baseline['issues'])
    original = [p['diagnostic_J_per_object'] for p in passes if p['variant'] == 'original']
    if all(v is not None and v > 0 for v in original) and abs(original[-1] / original[0] - 1) > .10:
        issues.append('original first/last J/object drift exceeds 10%')
    ratios = [p['diagnostic_original_to_batched_energy_ratio'] for p in pairs]
    complete = all(v is not None for v in ratios)
    report = dict(status='REVIEW' if issues else 'INTERNAL_AGREEMENT_ONLY', issues=issues, paired_rounds=pairs,
                  diagnostic_median_energy_ratio=statistics.median(ratios) if complete else None,
                  accepted_median_energy_ratio=statistics.median(ratios) if complete and not issues else None,
                  external_clock_validation='Inspect the concurrent Windows report and actual coverage separately.',
                  scope='GPU telemetry estimate only; one repeated object, four paired rounds in one process. '
                        'No whole-system energy, dataset energy, absolute calibration or A3 claim.')
    write_json(output / 'energy_summary.json', report)
    write_csv(output / 'energy_comparison.csv', [dict(round=p['round'], variant=p['variant'], status=p['status'],
        objects=p['objects'], duration_s=p['duration_raw_s'], ms_per_object=p['workload_ms_per_object'],
        average_W=p['average_W'], diagnostic_J_per_object=p['diagnostic_J_per_object'],
        accepted_J_per_object=p['accepted_J_per_object'], counter_to_power_ratio=p['counter_to_power_ratio']) for p in passes])
    print(json.dumps(report, indent=2), flush=True)
    print('Energy run complete; REVIEW results remain diagnostic. Saved:', output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--energy-iterations', type=int, default=400)
    parser.add_argument('--energy-rounds', type=int, default=4)
    args = parser.parse_args(argv)
    if args.energy_iterations < 1 or args.energy_rounds < 2 or args.energy_rounds % 2:
        parser.error('positive iterations and an even number of rounds >=2 required')
    import pynvml as nv
    import torch
    import profile_f2g_original as profile
    import benchmark_f2g_moe as benchmark
    if not torch.cuda.is_available():
        raise RuntimeError('Run in the Ubuntu F2G CUDA environment')
    nv.nvmlInit()
    original_compare = benchmark.compare
    try:
        props = torch.cuda.get_device_properties(0)
        uuid = getattr(props, 'uuid', None)
        if uuid:
            handle = nv.nvmlDeviceGetHandleByUUID(str(uuid))
        elif nv.nvmlDeviceGetCount() == 1 and torch.cuda.device_count() == 1:
            handle = nv.nvmlDeviceGetHandleByIndex(0)
        else:
            raise RuntimeError('Cannot verify Torch/NVML GPU identity on a multi-GPU system')
        def readable(value):
            return value.decode() if isinstance(value, bytes) else value
        try:
            limit = nv.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000
        except nv.NVMLError:
            limit = None
        gpu = dict(name=readable(nv.nvmlDeviceGetName(handle)), uuid=readable(nv.nvmlDeviceGetUUID(handle)),
                   torch_uuid=str(uuid), driver=readable(nv.nvmlSystemGetDriverVersion()), power_limit_W=limit)
        def compare(estimator, predict, profile_args, output, torch_module, np):
            # Reuse all actual-input and three-seed prediction checks and the separate latency control.
            original_compare(estimator, predict, profile_args, output, torch_module, np)
            energy_compare(estimator, predict, profile_args, output, torch_module, np, nv, handle,
                           gpu, args.energy_iterations, args.energy_rounds)
        benchmark.compare = compare
        profile.main(['--root', str(args.root), '--output', str(args.output), '--moe-ab',
                      '--trace-iterations', '0', '--rounds', '4', '--warmup', '30', '--iterations', '100'])
    finally:
        benchmark.compare = original_compare
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
