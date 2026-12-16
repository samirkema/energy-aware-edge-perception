#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
f2g_root="${F2G_ROOT:-$HOME/projects/f2g_pose}"
printf 'Starting A1 MoE energy runner: %s\n' "$f2g_root"
source "$f2g_root/.venv/bin/activate"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export F2G_RADIO_REPOSITORY="$f2g_root/third_party_local/RADIO"
export F2G_RADIO_CHECKPOINT="$f2g_root/weights/radio-v2.5-l_half.pth.tar"
cd -- "$f2g_root"
if ! python -c 'import pynvml'; then
    python -m pip install nvidia-ml-py
fi
python -u "$script_dir/test_f2g_energy.py"
python -u "$script_dir/test_f2g_moe_batched.py"
mkdir -p "$f2g_root/outputs"
run_output="$f2g_root/outputs/moe-energy-$(date +%Y%m%d-%H%M%S-%N)"
finish() {
    code=$?
    trap - EXIT
    mkdir -p "$run_output"
    cp -- "$run_output.console.log" "$run_output/console.log"
    printf '%s\n' "$code" > "$run_output/exit_code.txt"
    mkdir -p "$script_dir/../f2g-profile-results"
    cp -r -- "$run_output" "$script_dir/../f2g-profile-results/"
    printf 'Results/diagnostics copied to: %s\n' "$script_dir/../f2g-profile-results/$(basename "$run_output")"
    exit "$code"
}
trap finish EXIT
python -u "$script_dir/run_f2g_moe_energy.py" --root "$f2g_root" --output "$run_output" 2>&1 | tee "$run_output.console.log"
