#!/usr/bin/env bash
# O1: build TF32 / FP16 / mixed RADIO batch engines (isolated), predict 186 objects, decide by AUC50 margin.
# Optional: F2G_PRECISION_MODES="tf32 mixed" to limit modes. No timing here (A3/O2 reruns follow if accepted).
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
modes="${F2G_PRECISION_MODES:-tf32 fp16 mixed}"
run_output="$f2g_root/outputs/radio-precision-$(date +%Y%m%d-%H%M%S-%N)"
mkdir -p "$run_output/builds"
printf 'Starting O1 RADIO precision run: %s\n' "$run_output"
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
python -u "$script_dir/test_f2g_radio_precision.py" 2>&1 | tee "$run_output/console.log"
built=()
for mode in $modes; do
    echo "=== Building $mode engine (isolated process) ===" | tee -a "$run_output/console.log"
    if python -u "$script_dir/build_f2g_radio_precision.py" --root "$f2g_root" --from-run "$radio_reference" \
        --preflight "$preflight" --mode "$mode" --output "$run_output/builds/build-$mode" 2>&1 | tee -a "$run_output/console.log"; then
        built+=("$mode")
    else
        echo "Build of $mode failed; it is recorded and skipped." | tee -a "$run_output/console.log"
    fi
done
if [ "${#built[@]}" -eq 0 ]; then
    echo "No precision engine was built." | tee -a "$run_output/console.log"
    exit 1
fi
python -u "$script_dir/predict_f2g_radio_precision.py" --root "$f2g_root" --baseline "$baseline" \
    --combined-reference "$combined" --preflight "$preflight" --batch-check "$batch_check" \
    --builds "$run_output/builds" --modes "${built[@]}" --output "$run_output/predict" 2>&1 | tee -a "$run_output/console.log"
CUDA_VISIBLE_DEVICES="" python -u "$script_dir/evaluate_f2g_radio_precision.py" --root "$f2g_root" --baseline "$baseline" \
    --predictions "$run_output/predict" --modes "${built[@]}" --output "$run_output/accuracy" 2>&1 | tee -a "$run_output/console.log"
