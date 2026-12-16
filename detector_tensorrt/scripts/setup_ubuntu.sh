#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'Run this in Ubuntu x86_64, not Windows PowerShell.' >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L; then
  echo 'A working NVIDIA driver is required. See docs/ubuntu.md.' >&2
  exit 1
fi
command -v curl >/dev/null || { echo 'Install curl first: sudo apt install curl'; exit 1; }
if ! command -v uv >/dev/null && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  installer="$(mktemp)"
  trap 'rm -f -- "$installer"' EXIT
  curl -fL --retry 3 https://astral.sh/uv/install.sh -o "$installer"
  sh "$installer"
fi
export PATH="$HOME/.local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.10 --seed .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use a fresh Python 3.10 venv"'
uv pip install --python .venv/bin/python torch==2.14.1 torchvision==0.29.1 \
  --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -c constraints.txt -r requirements.txt
uv pip check --python .venv/bin/python
mkdir -p results
uv pip freeze --python .venv/bin/python > results/setup-packages.txt
source scripts/env.sh
python benchmark.py doctor
echo 'Environment ready. Next: bash scripts/run_all.sh --label desktop-rtx4060'
