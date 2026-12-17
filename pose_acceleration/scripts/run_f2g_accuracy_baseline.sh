#!/usr/bin/env bash
# Run the official evaluator on the fixed two-scene subset; preserve diagnostics.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
f2g_root="${F2G_ROOT:-$HOME/projects/f2g_pose}"
source "$f2g_root/.venv/bin/activate"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export F2G_RADIO_REPOSITORY="$f2g_root/third_party_local/RADIO"
export F2G_RADIO_CHECKPOINT="$f2g_root/weights/radio-v2.5-l_half.pth.tar"
variant="${F2G_ACCURACY_VARIANT:-original}"
case "$variant" in original|moe|both) ;; *) echo 'Expected original, moe or both variant'; exit 2 ;; esac
precision="${F2G_ACCURACY_PRECISION:-fp32}"
extra_args=(--variant "$variant" --precision "$precision")
if [[ "$variant" == moe || "$variant" == both ]]; then
    : "${F2G_ACCURACY_BASELINE:?Set F2G_ACCURACY_BASELINE to the successful original run}"
    extra_args+=(--baseline "$F2G_ACCURACY_BASELINE")
fi
if [[ "$variant" == both ]]; then
    : "${F2G_RADIO_REFERENCE:?Set F2G_RADIO_REFERENCE to the successful FP32 four-way run}"
    trt_sdk="${F2G_TRT_SDK:-$HOME/sdk/TensorRT-10.9.0.34}"
    export LD_LIBRARY_PATH="$trt_sdk/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    extra_args+=(--radio-reference "$F2G_RADIO_REFERENCE")
    python -u "$script_dir/test_f2g_accuracy_radio.py"
fi
suffix=""
if [[ "$precision" != fp32 ]]; then suffix="-$precision"; fi
run_output="$f2g_root/outputs/accuracy-$variant$suffix-$(date +%Y%m%d-%H%M%S-%N)"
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
python -u "$script_dir/run_f2g_accuracy_baseline.py" --root "$f2g_root" --output "$run_output" "${extra_args[@]}" 2>&1 | tee "$run_output/console.log"
