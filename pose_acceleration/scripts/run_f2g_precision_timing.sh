#!/usr/bin/env bash
# O1 part 2: timing of the final configuration with each accepted reduced-precision RADIO engine (C0, C5, C7-C9).
# Extra arguments pass through, e.g. --rounds 1 --sweeps 1 for a quick check.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
f2g_root="${F2G_ROOT:-$HOME/projects/f2g_pose}"
source "$f2g_root/.venv/bin/activate"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
trt_sdk="${F2G_TRT_SDK:-$HOME/sdk/TensorRT-10.9.0.34}"
export LD_LIBRARY_PATH="$trt_sdk/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export F2G_RADIO_REPOSITORY="$f2g_root/third_party_local/RADIO"
export F2G_RADIO_CHECKPOINT="$f2g_root/weights/radio-v2.5-l_half.pth.tar"
baseline="${F2G_ACCURACY_BASELINE:-$f2g_root/outputs/accuracy-original-20261203-134602-246375337}"
combined="${F2G_COMBINED_REFERENCE:-$f2g_root/outputs/accuracy-both-20261203-212926-145820678}"
radio_reference="${F2G_RADIO_REFERENCE:-$f2g_root/outputs/radio-moe-ab-20261203-155406-856254026}"
preflight="${F2G_BATCH_PREFLIGHT:-$f2g_root/outputs/batch-preflight-20261203-214306-785801319}"
batch_check="${F2G_BATCH_CHECK:-$f2g_root/outputs/radio-batch-check-20261204-084108-296173264}"
precision_run="${F2G_PRECISION_RUN:-$f2g_root/outputs/radio-precision-20261204-212611-824568460}"
run_output="$f2g_root/outputs/precision-ablation-$(date +%Y%m%d-%H%M%S-%N)"
mkdir -p "$run_output"
printf 'Starting O1 precision timing (A3 subset): %s\n' "$run_output"
finish() {
    code=$?
    trap - EXIT
    printf '%s\n' "$code" > "$run_output/exit_code.txt"
    mkdir -p "$script_dir/../f2g-profile-results"
    cp -r -- "$run_output" "$script_dir/../f2g-profile-results/"
    printf 'Results/diagnostics copied to: %s\n' "$script_dir/../f2g-profile-results/$(basename "$run_output")"
    exit "$code"
}
trap finish EXIT
cd -- "$f2g_root"
python -u "$script_dir/test_f2g_ablation.py" 2>&1 | tee "$run_output/console.log"
python -u "$script_dir/test_f2g_radio_precision.py" 2>&1 | tee -a "$run_output/console.log"
python -u "$script_dir/test_f2g_pipeline_perf.py" 2>&1 | tee -a "$run_output/console.log"
python -u "$script_dir/benchmark_f2g_ablation.py" --root "$f2g_root" --baseline "$baseline" \
    --combined-reference "$combined" --radio-reference "$radio_reference" --preflight "$preflight" \
    --batch-check "$batch_check" --build-report "$batch_check/build/build_status.json" \
    --output "$run_output" --conditions C0 C5 C7 C8 C9 --precision-run "$precision_run" "$@" 2>&1 | tee -a "$run_output/console.log"
