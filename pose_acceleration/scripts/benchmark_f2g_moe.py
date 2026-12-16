"""Correctness-gated original/batched MoE comparison in the existing F2G env."""
from __future__ import annotations

from contextlib import nullcontext
import inspect
from pathlib import Path
import statistics
import time

from f2g_moe_batched import BatchedMoeContext
from profile_f2g_original import ComponentRanges, digest, install_ranges, run_pass, stats, write_json


def compare(estimator, predict, args, output, torch, np):
    from f2g_pose.transformer import MoeMlp
    modules = [(name, module) for name, module in estimator.model.base_model.encoder.named_modules()
               if isinstance(module, MoeMlp)]
    if not modules:
        raise RuntimeError("This checkpoint contains no MoeMlp modules")
    source = inspect.getsourcefile(MoeMlp)
    write_json(output / "moe_config.json", dict(
        algorithm="Dense batched expert GEMMs; same gate/top-k, FP32, no expert-mask Python branches",
        original_source=source, original_source_sha256=digest(Path(source)),
        modules=[dict(path=name, experts=module.num_experts, top_k=module.top_k) for name, module in modules],
        script_hashes={name: digest(Path(__file__).with_name(name))
                       for name in ("benchmark_f2g_moe.py", "f2g_moe_batched.py", "profile_f2g_original.py")},
        rounds=args.rounds, measurements_per_pass=args.iterations, warmup_per_pass=args.warmup,
        scope="Repeated ROPE example, pose mode unchanged. Four paired rounds by default; not independent process restarts.",
        packing="Packed copies created outside each optimized timing pass; added allocated memory is measured.",
        quality="Numerical equivalence checks only; not a held-out pose accuracy evaluation."))

    rtol, atol = 1e-4, 1e-5
    checks = []
    validation = dict(status="RUNNING", rtol=rtol, atol=atol, checks=checks)
    write_json(output / "correctness.json", validation)
    captured, handles = {}, []
    original_seed = estimator.seed
    seeds = list(dict.fromkeys([original_seed, original_seed + 1, original_seed + 2]))

    def capture(name):
        def hook(module, inputs, result):
            if name in captured:
                raise RuntimeError("Expected one call per MoE block")
            captured[name] = (inputs[0].detach().clone(), result.detach().clone())
        return hook

    def check_array(label, actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            checks.append(dict(name=label, passed=False, reason="shape mismatch or nonfinite values"))
            raise AssertionError("Invalid output: " + label)
        difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        passed = bool(np.all(difference <= atol + rtol * np.abs(expected)))
        checks.append(dict(name=label, passed=passed, max_abs=float(difference.max(initial=0)),
                           rms=float(np.sqrt(np.mean(difference**2))) if difference.size else 0.0))
        if not passed:
            raise AssertionError("Numerical equivalence failed: " + label)

    print("Checking actual MoE inputs and complete predictions for three point-sampling seeds...", flush=True)
    try:
        for name, module in modules:
            handles.append(module.register_forward_hook(capture(name)))
        reference = predict()
        for handle in handles:
            handle.remove()
        handles.clear()
        if set(captured) != {name for name, _ in modules}:
            raise RuntimeError("Not all expected MoE blocks were executed")
        references = {original_seed: reference}
        for seed in seeds[1:]:
            estimator.seed = seed
            references[seed] = predict()
        with BatchedMoeContext(modules) as packed, torch.inference_mode():
            validation["packed_weight_MiB"] = packed.packed_bytes / 2**20
            for name, _ in modules:
                x, expected = captured[name]
                actual = packed.adapters[name](x)
                check_array("MoE/" + name, actual.cpu().numpy(), expected.cpu().numpy())
            for seed in seeds:
                estimator.seed = seed
                actual = predict()
                expected = references[seed]
                for key in ("rotation", "translation_m", "size_m", "points_cam_m"):
                    if key in expected:
                        check_array(f"seed={seed}/{key}", actual[key], expected[key])
            del x, actual, expected
        validation["status"] = "PASS"
    except Exception as exc:
        validation["status"] = "FAILED; benchmark stopped"
        validation["error"] = repr(exc)
        raise
    finally:
        estimator.seed = original_seed
        for handle in handles:
            handle.remove()
        captured.clear()
        write_json(output / "correctness.json", validation)
    print("Correctness checks passed. Starting paired timing passes...", flush=True)

    passes = []
    for round_index in range(args.rounds):
        order = ("original", "batched") if round_index % 2 == 0 else ("batched", "original")
        for variant in order:
            torch.cuda.synchronize()
            preparation_start = time.perf_counter()
            context = BatchedMoeContext(modules) if variant == "batched" else nullcontext()
            with context as packed:
                torch.cuda.synchronize()
                preparation_s = time.perf_counter() - preparation_start
                for _ in range(args.warmup):
                    predict()
                name = f"round-{round_index+1:02d}-{variant}"
                _, result = run_pass(predict, torch, args.iterations, output, name)
                result.update(round=round_index+1, variant=variant, preparation_s=preparation_s,
                              packed_weight_MiB=packed.packed_bytes / 2**20 if packed else 0.0)
                passes.append(result)
                write_json(output / "timing_passes.json", passes)

    # A separate diagnostic pass for nested component timing. These are excluded
    # from the uninstrumented prediction-latency comparison above.
    component_reports = {}
    for variant in ("original", "batched"):
        context = BatchedMoeContext(modules) if variant == "batched" else nullcontext()
        with context:
            for _ in range(args.warmup):
                predict()
            with ComponentRanges(torch) as ranges:
                install_ranges(ranges, estimator)
                for _ in range(5):
                    ranges.begin()
                    predict()
                    torch.cuda.synchronize()
                    ranges.collect()
                rows, result = run_pass(predict, torch, args.iterations, output, "components-" + variant, ranges)
            metrics = ("model", "moe", "radio", "feature_lifting", "dgcnn", "transformer_excl_moe", "decoders", "other_model")
            result["cuda_timings"] = {name: stats([row[name+"_cuda_ms"] for row in rows]) for name in metrics}
            ordinary_mean = statistics.mean(p["latency"]["mean_ms"] for p in passes if p["variant"] == variant)
            result["instrumentation_difference_pct"] = 100 * (result["latency"]["mean_ms"] / ordinary_mean - 1)
            component_reports[variant] = result
            write_json(output / "component_comparison.json", component_reports)

    pairs = []
    for round_index in range(1, args.rounds + 1):
        pair = {p["variant"]: p["latency"]["mean_ms"] for p in passes if p["round"] == round_index}
        pairs.append(dict(round=round_index, original_ms=pair["original"], batched_ms=pair["batched"],
                          speedup=pair["original"] / pair["batched"]))
    speedup = statistics.median(p["speedup"] for p in pairs)
    by_variant = {variant: [p for p in passes if p["variant"] == variant] for variant in ("original", "batched")}
    run_means = {variant: [p["latency"]["mean_ms"] for p in rows] for variant, rows in by_variant.items()}
    memory = {variant: max(p["peak_allocated_MiB"] for p in rows) for variant, rows in by_variant.items()}
    drift = 100 * (run_means["original"][-1] / run_means["original"][0] - 1)
    moe_speedup = component_reports["original"]["cuda_timings"]["moe"]["mean_ms"] / component_reports["batched"]["cuda_timings"]["moe"]["mean_ms"]
    issues = []
    if any(p["clocks"]["status"] != "OK" for p in passes + list(component_reports.values())):
        issues.append("Host clocks disagree; absolute wall latency and speedup require review")
    if abs(drift) > 10:
        issues.append("Original latency drift exceeds 10%; repeat under stable conditions")
    if any(abs(p["instrumentation_difference_pct"]) > 10 for p in component_reports.values()):
        issues.append("Component pass differs by more than 10% from normal inference; component attribution is provisional")
    report = dict(correctness=validation, paired_rounds=pairs, median_paired_speedup=speedup,
                  mean_latency_ms={name: statistics.mean(values) for name, values in run_means.items()},
                  per_pass_mean_latency_ms=run_means, peak_allocated_MiB=memory,
                  moe_diagnostic_speedup=moe_speedup, original_drift_pct=drift, issues=issues,
                  status="REVIEW" if issues else "COMPARISON_COMPLETE",
                  scope="One ROPE object, three validation seeds, repeated timing passes in one process. No dataset-accuracy or publication claim.")
    write_json(output / "summary.json", report)
    lines = ["F2G MoE v1: original vs dense batched experts (FP32, TF32 off)",
             f"Numerical equivalence: {validation['status']} (rtol={rtol}, atol={atol})", "",
             "Variant       mean wall ms    peak allocated MiB"]
    for variant in ("original", "batched"):
        lines.append(f"{variant:<12} {report['mean_latency_ms'][variant]:12.3f} {memory[variant]:21.1f}")
    lines += ["", f"Median paired prediction speedup: {speedup:.3f}x (above 1 means faster)",
              f"MoE CUDA-event speedup in separate instrumented passes: {moe_speedup:.3f}x",
              f"Packed weight copies: {validation['packed_weight_MiB']:.1f} MiB, plus intermediate tensors",
              f"Original first/last pass drift: {drift:+.2f}%", "",
              "Per-pair speedups: " + ", ".join(f"{pair['speedup']:.3f}x" for pair in pairs),
              "All expert tokens are still computed; this change targets launch/synchronization overhead.",
              "CUDA-event times include stream gaps. Component passes are separate from wall latency passes.",
              "These are repeated passes of one object, not independent process runs or accuracy evaluation."]
    lines += ["REVIEW: " + issue for issue in issues]
    if speedup <= 1:
        lines.append("No end-to-end speedup observed; retain the original for this workload.")
    (output / "summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n\nSaved comparison: {output}", flush=True)
