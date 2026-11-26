#!/usr/bin/env bash
# Installs F2G-Pose by following its official guide (models/F2G-Pose/docs/INSTALL.md):
#   1. Python 3.10 environment with the tested dependencies (PyTorch 2.4.0 + CUDA 12.4 wheels)
#   2. build the pointnet2_ops and chamfer CUDA extensions, install f2g-pose
#   3. RADIO v2.5-L backbone (pinned revision + weights, SHA-256 checked)
#   4. F2G-Pose weights (SHA-256 checked)
#   5. checks: F2G-Pose tests, then our pose-accuracy / pose-perf on the bundled ROPE sample
#
# Needs Linux, an NVIDIA GPU and a CUDA 12 toolkit (nvcc). Works on the RTX laptop and on
# Google Colab. Re-running skips the steps already done. Downloads ≈ 4 GB (wheels + 1.5 GB weights).
#
# Usage:   bash scripts/install_f2g.sh
# Options (environment variables): CUDA_HOME, TORCH_CUDA_ARCH_LIST (default: detected GPU),
#          MAX_JOBS (default 4), SKIP_CHECKS=1
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
F2G="$PROJECT/models/F2G-Pose"
RADIO_COMMIT=fbd19ec1e68483482d7d96a59cb639880a8b33ed
RADIO_URL='https://huggingface.co/nvidia/RADIO/resolve/main/radio-v2.5-l_half.pth.tar?download=true'
RADIO_SHA=50324e8cb086885126a896ad9ecbac46355cf0e4c1d8363763b01693a4618ff1
F2G_URL='https://huggingface.co/J3rr1/F2G-Pose/resolve/main/f2g-pose.pt?download=true'
F2G_SHA=bff06bd58a42fd805d8232f9ab7b4612b8eb833edf6b6cccd23e5040a8c9ca18

CURRENT_STEP="start"
step() { CURRENT_STEP="$*"; echo; echo "[$(date +%T)] == $*"; }
die() { echo "ERROR in step '$CURRENT_STEP': $*" >&2; exit 1; }
# Any failing command: say where, so the cause is the last line of the output
trap 'echo "ERROR in step '"'"'$CURRENT_STEP'"'"' (line $LINENO): $BASH_COMMAND" >&2' ERR

# --------------------------------------------------------------------------- 0. machine
step "0. Machine"
[[ $(uname -s) == Linux ]] || die "F2G-Pose needs Linux + an NVIDIA GPU (this is $(uname -s)). Run this on the RTX laptop or on Colab."
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no NVIDIA driver/GPU"
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader

if [[ -z ${CUDA_HOME:-} ]]; then
  for d in /usr/local/cuda-12.4 /usr/local/cuda; do [[ -x $d/bin/nvcc ]] && CUDA_HOME=$d && break; done
fi
[[ -n ${CUDA_HOME:-} && -x $CUDA_HOME/bin/nvcc ]] || die "CUDA toolkit (nvcc) not found. Install the CUDA 12.4 toolkit, or set CUDA_HOME."
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
nvcc_version=$("$CUDA_HOME/bin/nvcc" --version | grep -o 'release [0-9.]*' | cut -d' ' -f2)
echo "nvcc $nvcc_version in $CUDA_HOME"
[[ $nvcc_version == 12.* ]] || die "CUDA $nvcc_version found; the PyTorch wheels are built for CUDA 12 (12.4 tested)"
[[ $nvcc_version == 12.4 ]] || echo "note: tested with CUDA 12.4; $nvcc_version should work (same major version)"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}"
export MAX_JOBS="${MAX_JOBS:-4}"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST MAX_JOBS=$MAX_JOBS"

if [[ ! -d $F2G/.git ]]; then
  step "Cloning F2G-Pose into models/F2G-Pose"
  git clone https://github.com/jrryzh/F2G-Pose.git "$F2G"
fi
cd "$F2G"

# --------------------------------------------------------------------------- 1. environment
step "1. Python 3.10 environment (.venv)"
# The CUDA extensions are compiled against this Python: its headers (Python.h) must exist.
# A system python3.10 often lacks them (Colab, Ubuntu without python3.10-dev), so uv's own Python 3.10 is preferred.
has_headers() { "$1" -c "import os, sysconfig, sys; sys.exit(not os.path.isfile(os.path.join(sysconfig.get_paths()['include'], 'Python.h')))" 2>/dev/null; }
if [[ -x .venv/bin/python ]] && ! has_headers .venv/bin/python; then
  echo "existing .venv has no Python headers: rebuilding it"
  rm -rf .venv
fi
if [[ ! -x .venv/bin/python ]]; then
  rm -rf .venv
  if command -v uv >/dev/null || python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --user uv 2>/dev/null; then
    echo "creating .venv with uv's Python 3.10 (headers included)"
    if command -v uv >/dev/null; then uv venv --python 3.10 --seed .venv; else python3 -m uv venv --python 3.10 --seed .venv; fi
  elif command -v python3.10 >/dev/null && has_headers python3.10; then
    echo "uv unavailable: using the system python3.10"
    python3.10 -m venv .venv
  else
    die "need Python 3.10 with headers: install uv (pip install uv), or sudo apt install python3.10-venv python3.10-dev"
  fi
fi
has_headers .venv/bin/python || die "Python headers (Python.h) missing in .venv: the CUDA extensions cannot be compiled"
PY="$F2G/.venv/bin/python"
"$PY" --version
"$PY" -m pip install -q -r requirements-lock-cu124.txt
"$PY" -m pip install -q pycocotools nvidia-ml-py   # needed by evaluation/run.py
"$PY" -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0))"

# --------------------------------------------------------------------------- 2. CUDA extensions
step "2. CUDA extensions (pointnet2_ops, chamfer) and f2g-pose"
if "$PY" -c "import pointnet2_ops._ext, chamfer" 2>/dev/null; then
  echo "already built"
else
  "$PY" -c "import torch; print('compiling for torch', torch.__version__, '(CUDA', torch.version.cuda + ') with nvcc $nvcc_version, arch $TORCH_CUDA_ARCH_LIST')"
  rm -rf third_party/pointnet2_ops/build third_party/chamfer/build
  "$PY" -m pip install --no-build-isolation --no-deps -v ./third_party/pointnet2_ops ./third_party/chamfer 2>&1 | tail -40
  "$PY" -c "import pointnet2_ops._ext, chamfer; print('extensions OK')" || die "CUDA extensions failed to build (compiler output above)"
fi
"$PY" -m pip install -q -e '.[demo,test]'

# --------------------------------------------------------------------------- 3. RADIO
step "3. RADIO v2.5-L"
[[ -d third_party_local/RADIO/.git ]] || git clone -q https://github.com/NVlabs/RADIO.git third_party_local/RADIO
git -C third_party_local/RADIO checkout -q "$RADIO_COMMIT"
if [[ -f weights/radio-v2.5-l_half.pth.tar ]]; then
  echo "weights already present"
else
  echo "downloading radio-v2.5-l_half.pth.tar (1.1 GB)..."
  "$PY" scripts/download_weights.py --url "$RADIO_URL" --sha256 "$RADIO_SHA" --output weights/radio-v2.5-l_half.pth.tar
fi

# --------------------------------------------------------------------------- 4. F2G-Pose weights
step "4. F2G-Pose weights"
if [[ -f weights/f2g-pose.pt ]]; then
  echo "weights already present"
else
  echo "downloading f2g-pose.pt (366 MB)..."
  "$PY" scripts/download_weights.py --url "$F2G_URL" --sha256 "$F2G_SHA" --output weights/f2g-pose.pt
fi

# Environment for later shells: source models/F2G-Pose/f2g_env.sh
cat > f2g_env.sh <<EOF
# Generated by scripts/install_f2g.sh
export CUDA_HOME="$CUDA_HOME"
export F2G_RADIO_REPOSITORY="$F2G/third_party_local/RADIO"
export F2G_RADIO_CHECKPOINT="$F2G/weights/radio-v2.5-l_half.pth.tar"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export PATH="$F2G/.venv/bin:\$PATH"
EOF
# shellcheck disable=SC1091
source f2g_env.sh

# --------------------------------------------------------------------------- 5. checks
if [[ ${SKIP_CHECKS:-0} != 1 ]]; then
  step "5a. F2G-Pose checks (pytest, pip check, CLI)"
  "$PY" -m pytest tests -q
  "$PY" -m pip check || echo "note: pip check reported conflicts (see above)"
  f2g-pose --help >/dev/null && echo "f2g-pose CLI OK"

  step "5b. Our evaluator on the bundled ROPE sample (results in a temporary folder)"
  OUT=$(mktemp -d)
  cd "$PROJECT"
  "$PY" evaluation/run.py pose-accuracy --batch-size 1 --workers 0 --metric-workers 1 --out "$OUT"
  "$PY" evaluation/run.py pose-perf --both-modes --runs 1 --frames 50 --warmup 10 --out "$OUT"
  echo "smoke-test results: $OUT"
fi

step "Done"
cat <<EOF
F2G-Pose is installed in models/F2G-Pose (environment: models/F2G-Pose/.venv).
In a new shell:   source models/F2G-Pose/f2g_env.sh
Then, e.g.:       python evaluation/run.py pose-perf --both-modes --runs 10 --data-root /path/to/Omni6DPose/ROPE
EOF
