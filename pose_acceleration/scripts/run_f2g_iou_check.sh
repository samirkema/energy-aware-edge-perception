#!/usr/bin/env bash
# CPU-only: explain the capacity-4 IoU jump of flashlight object 80. No model load, no GPU.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
f2g_root="${F2G_ROOT:-$HOME/projects/f2g_pose}"
source "$f2g_root/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=""
run_output="$f2g_root/outputs/iou-check-$(date +%Y%m%d-%H%M%S-%N)"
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
cp -- "$script_dir/diagnose_f2g_iou_jump.py" "$run_output/"
python -u "$script_dir/diagnose_f2g_iou_jump.py" \
    --saved-accuracy "${F2G_SAVED_ACCURACY:-$f2g_root/outputs/batch-saved-accuracy-20261204-092654-753891507}" \
    --batch-run "${F2G_BATCH_CHECK:-$f2g_root/outputs/radio-batch-check-20261204-084108-296173264}" \
    --baseline "${F2G_ACCURACY_BASELINE:-$f2g_root/outputs/accuracy-original-20261203-134602-246375337}" \
    --output "$run_output" "$@" 2>&1 | tee "$run_output/console.log"
