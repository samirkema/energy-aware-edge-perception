#!/usr/bin/env bash
# Run from Ubuntu. Uses the existing F2G environment and exports results to Windows.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
workspace="$(cd -- "$script_dir/.." && pwd -P)"
f2g_root="${F2G_ROOT:-$HOME/projects/f2g_pose}"
teammate_source="${F2G_TEAMMATE_SOURCE:-$workspace/f2g-radio-update/0f0df79dba96-HeYYBAbg/source}"
trt_sdk="${F2G_TRT_SDK:-$HOME/sdk/TensorRT-10.9.0.34}"
build_from_run=""
profile_entry="$script_dir/profile_f2g_original.py"
if [[ "${F2G_PROFILE_DETAILS:-0}" == 1 ]]; then
  profile_entry="$script_dir/profile_f2g_bottlenecks.py"
  if [[ "${F2G_RADIO_MODE:-fp16}" != fp32 ]]; then
    echo 'Detailed profiling requires F2G_RADIO_MODE=fp32.' >&2
    exit 2
  fi
fi
if (( $# )); then
  if [[ $# != 2 || "$1" != --build-from-run ]]; then
    printf 'Usage: %s [--build-from-run /path/to/previous/run]\n' "$0" >&2
    exit 2
  fi
  build_from_run="$2"
fi
cd -- "$f2g_root"
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$trt_sdk/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export F2G_RADIO_REPOSITORY="$f2g_root/third_party_local/RADIO"
export F2G_RADIO_CHECKPOINT="$f2g_root/weights/radio-v2.5-l_half.pth.tar"
mkdir -p -- "$f2g_root/outputs"

# Each invocation finishes (and releases its process memory) before the next.
# Preserve exit status and diagnostics even if the kernel kills Python.
run_logged() {
  local run_output="$1" expected_summary="$2"
  shift 2
  local run_log="$run_output.console.log"
  local run_status log_status run_complete=false
  local -a run_codes
  set +e
  "$@" 2>&1 | tee "$run_log"
  run_codes=("${PIPESTATUS[@]}")
  set -e
  run_status="${run_codes[0]}"
  log_status="${run_codes[1]}"
  mkdir -p -- "$run_output"
  cp -n -- "$run_log" "$run_output/console.log"
  if (( run_status == 0 )) && [[ -f "$run_output/$expected_summary" ]]; then
    run_complete=true
  elif (( run_status == 0 )); then
    run_status=1
  fi
  printf '{"python_exit_code":%s,"log_exit_code":%s,"summary_present_and_python_succeeded":%s}\n' \
    "${run_codes[0]}" "$log_status" "$run_complete" > "$run_output/runner_status.json"
  free -h > "$run_output/system-memory-after.txt" 2>&1 || true
  { dmesg -T 2>&1 | tail -n 40; } > "$run_output/kernel-log-tail.txt" || true
  mkdir -p -- "$workspace/f2g-profile-results"
  cp -rn -- "$run_output" "$workspace/f2g-profile-results/"
  printf 'Python exit code: %s; completed summary: %s\n' "${run_codes[0]}" "$run_complete"
  printf 'Results/diagnostics copied to: %s/f2g-profile-results/%s\n' "$workspace" "$(basename -- "$run_output")"
  if (( run_status == 0 && log_status != 0 )); then
    run_status="$log_status"
  fi
  return "$run_status"
}

python "$script_dir/test_f2g_radio_moe.py"
python "$script_dir/test_build_f2g_radio_engine.py"
python "$script_dir/test_f2g_moe_batched.py"
if [[ "${F2G_PROFILE_DETAILS:-0}" == 1 ]]; then
  python "$script_dir/test_f2g_bottlenecks.py"
fi
if [[ -n "$build_from_run" ]]; then
  build_output="$f2g_root/outputs/radio-engine-build-$(date +%Y%m%d-%H%M%S-%N)"
  run_logged "$build_output" build_summary.json \
    python -u "$script_dir/build_f2g_radio_engine.py" \
    --root "$f2g_root" --from-run "$build_from_run" --output "$build_output" \
    --mode "${F2G_RADIO_MODE:-fp16}"
fi
run_output="$f2g_root/outputs/radio-moe-ab-$(date +%Y%m%d-%H%M%S-%N)"
run_logged "$run_output" summary.json python -u "$profile_entry" \
  --root "$f2g_root" \
  --radio-moe-ab --teammate-source "$teammate_source" \
  --radio-trt-mode "${F2G_RADIO_MODE:-fp16}" --radio-workspace-gb 2 \
  --rounds 4 --warmup 30 --iterations 100 --trace-iterations 0 \
  --output "$run_output"
