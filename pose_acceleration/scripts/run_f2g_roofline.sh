#!/usr/bin/env bash
# Roofline inputs (diagnostic): GPU ceilings + FLOPs/bytes per F2G component. No TensorRT, no timing claims.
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
preflight="${F2G_BATCH_PREFLIGHT:-$f2g_root/outputs/batch-preflight-20261203-214306-785801319}"
run_output="$f2g_root/outputs/roofline-$(date +%Y%m%d-%H%M%S-%N)"
mkdir -p "$run_output"
printf 'Starting roofline inputs: %s\n' "$run_output"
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
python -u "$script_dir/probe_f2g_roofline.py" --root "$f2g_root" --baseline "$baseline" \
    --combined-reference "$combined" --preflight "$preflight" --output "$run_output" "$@" 2>&1 | tee "$run_output/console.log"
