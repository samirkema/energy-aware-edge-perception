#!/usr/bin/env bash
# Camera-ready: one-session timing with sparse top-2 MoE (C14) next to the R1 conditions.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
F2G_CONDITIONS='C0 C5 C9 C12 C13 C14' F2G_RUN_PREFIX=sparse-ablation exec bash "$script_dir/run_f2g_rebuttal_timing.sh" "$@"
