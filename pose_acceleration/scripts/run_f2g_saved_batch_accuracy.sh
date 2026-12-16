#!/usr/bin/env bash
# CPU-only evaluation of existing predictions; no model load or engine build.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
f2g_root="${F2G_ROOT:-$HOME/projects/f2g_pose}"
source "$f2g_root/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=""
run_output="$f2g_root/outputs/batch-saved-accuracy-$(date +%Y%m%d-%H%M%S-%N)"
mkdir -p "$run_output"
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
python -u "$script_dir/test_f2g_saved_batch_accuracy.py" 2>&1 | tee "$run_output/console.log"
python -u "$script_dir/evaluate_f2g_saved_batch.py" --root "$f2g_root" \
    --baseline "${F2G_ACCURACY_BASELINE:-$f2g_root/outputs/accuracy-original-20261203-134602-246375337}" \
    --batch-run "${F2G_BATCH_FAILURE:-$f2g_root/outputs/radio-batch-check-20261204-084108-296173264}" \
    --output "$run_output" 2>&1 | tee -a "$run_output/console.log"
