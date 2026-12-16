#!/usr/bin/env bash
# Laptop step 27: pin the successful December 3 accuracy/engine references.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export F2G_ROOT="${F2G_ROOT:-$HOME/projects/f2g_pose}"
export F2G_ACCURACY_VARIANT=both
export F2G_ACCURACY_BASELINE="${F2G_ACCURACY_BASELINE:-$F2G_ROOT/outputs/accuracy-original-20261203-134602-246375337}"
export F2G_RADIO_REFERENCE="${F2G_RADIO_REFERENCE:-$F2G_ROOT/outputs/radio-moe-ab-20261203-155406-856254026}"
printf 'Combined accuracy: RADIO FP32 + batched MoE, fixed 186-object subset.\n'
printf 'Original reference: %s\nEngine reference: %s\n' "$F2G_ACCURACY_BASELINE" "$F2G_RADIO_REFERENCE"
exec bash "$script_dir/run_f2g_accuracy_baseline.sh"
