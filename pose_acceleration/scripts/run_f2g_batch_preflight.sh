#!/usr/bin/env bash
# Check same-frame original/MoE batching before changing TensorRT profiles.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
f2g_root="${F2G_ROOT:-$HOME/projects/f2g_pose}"
source "$f2g_root/.venv/bin/activate"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export F2G_RADIO_REPOSITORY="$f2g_root/third_party_local/RADIO"
export F2G_RADIO_CHECKPOINT="$f2g_root/weights/radio-v2.5-l_half.pth.tar"
baseline="${F2G_ACCURACY_BASELINE:-$f2g_root/outputs/accuracy-original-20261203-134602-246375337}"
combined="${F2G_COMBINED_REFERENCE:-$f2g_root/outputs/accuracy-both-20261203-212926-145820678}"
run_output="$f2g_root/outputs/batch-preflight-$(date +%Y%m%d-%H%M%S-%N)"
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
python -u "$script_dir/test_f2g_frame_batches.py"
python -u "$script_dir/run_f2g_batch_preflight.py" --root "$f2g_root" --baseline "$baseline" \
    --combined-reference "$combined" --output "$run_output" 2>&1 | tee "$run_output/console.log"
