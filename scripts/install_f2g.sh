#!/usr/bin/env bash
# Installs F2G-Pose by following its official guide (models/F2G-Pose/docs/INSTALL.md):
#   1. Python 3.10 environment with the tested dependencies (PyTorch 2.4.0 + CUDA 12.4 wheels)
#   2. build the pointnet2_ops and chamfer CUDA extensions, install f2g-pose
#   3. RADIO v2.5-L backbone (pinned revision + weights, SHA-256 checked)
#   4. F2G-Pose weights (SHA-256 checked)
#   5. checks: F2G-Pose tests, then our pose-accuracy / pose-perf on the bundled ROPE sample
#
# Needs Linux, an NVIDIA GPU and a CUDA 12 compiler (nvcc 12.x) to build the two extensions:
# PyTorch 2.4.0 is a CUDA 12.4 build and refuses another major CUDA version. Works on the RTX
# laptop and on Google Colab. Re-running skips the steps already done. Downloads ≈ 4 GB.
#
# Usage:   bash scripts/install_f2g.sh
# Options (environment variables): CUDA_HOME, TORCH_CUDA_ARCH_LIST (default: detected GPU),
#          MAX_JOBS (default 4), SKIP_CHECKS=1,
#          F2G_INSTALL_CUDA12=1: if no nvcc 12.x is found (e.g. Colab now ships CUDA 13), install the
#          first complete CUDA 12.x compiler + headers from NVIDIA's apt repository (needs root; on
#          Ubuntu 24.04 that is 12.6, as 12.4 is not published there). Set by the Colab notebook.
#          (NVIDIA's nvidia-cuda-nvcc-cu12 12.4 PyPI wheel cannot be used: it only ships ptxas.)
#          F2G_TENSORRT=1: also install TensorRT 10 (≈ 1.5 GB) for --radio-backend tensorrt.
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

nvcc_of() { "$1/bin/nvcc" --version 2>/dev/null | grep -o 'release [0-9.]*' | cut -d' ' -f2; }

find_cuda12() {  # sets CUDA_HOME to a CUDA 12.x toolkit if one is installed (12.4 first)
  local d
  for d in ${CUDA_HOME:-} /usr/local/cuda-12.4 /usr/local/cuda-12.* /usr/local/cuda; do
    [[ -n $d && -x $d/bin/nvcc && $(nvcc_of "$d") == 12.* ]] && { CUDA_HOME=$d; return 0; }
  done
  return 1
}

# Output captured first, never "apt-cache ... | grep -q": grep -q stops at the first match, apt-cache then
# gets SIGPIPE (exit 141), and with pipefail the test fails although the package exists.
has_candidate() { local out; out=$(apt-cache policy "$1" 2>/dev/null) || return 1; [[ $out =~ Candidate:\ [0-9] ]]; }

install_cuda12() {  # CUDA 12 compiler + the headers PyTorch extensions include, from NVIDIA's apt repository
  [[ $(id -u) == 0 ]] && command -v apt-get >/dev/null || die "installing CUDA 12 needs root and apt-get"
  . /etc/os-release
  local repo="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64" v
  echo "installing a CUDA 12 compiler from $repo"
  if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
    curl -fsSL -o /tmp/cuda-keyring.deb "$repo/cuda-keyring_1.1-1_all.deb"
    dpkg -i /tmp/cuda-keyring.deb >/dev/null
  fi
  apt-get update -qq || true   # a broken third-party source (Colab has some) must not stop us
  # "apt-cache show" succeeds even for a package with no installable version, so check the candidate.
  # NVIDIA's ubuntu2404 repository (Colab) has no 12.4: take the first 12.x where every package exists.
  local required=(cuda-nvcc cuda-cudart-dev cuda-cccl libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev)
  local optional=(cuda-nvrtc-dev cuda-nvtx cuda-profiler-api)
  local p pkgs ok
  for v in 12-4 12-5 12-6 12-8 12-9; do  # 12.4 = PyTorch's version; a later 12.x also works (same major version)
    ok=1; pkgs=()
    for p in "${required[@]}"; do has_candidate "$p-$v" && pkgs+=("$p-$v") || { ok=0; break; }; done
    [[ $ok == 1 ]] || { echo "CUDA ${v/-/.}: not available in this repository"; continue; }
    for p in "${optional[@]}"; do has_candidate "$p-$v" && pkgs+=("$p-$v"); done
    echo "CUDA ${v/-/.}: installing ${pkgs[*]}"
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${pkgs[@]}" >/dev/null
    CUDA_HOME="/usr/local/cuda-${v/-/.}"
    [[ -x $CUDA_HOME/bin/nvcc ]] || die "installed CUDA ${v/-/.} but $CUDA_HOME/bin/nvcc is missing"
    return 0
  done
  local diag; diag=$(apt-cache policy cuda-nvcc-12-6 2>&1 || true)
  echo "apt diagnostic (cuda-nvcc-12-6):"; sed -n '1,8p' <<<"$diag"
  die "no CUDA 12 compiler package in $repo"
}

ensure_cuda12() {  # only needed to compile the extensions
  if ! find_cuda12; then
    local found="none"
    for d in ${CUDA_HOME:-} /usr/local/cuda; do [[ -x $d/bin/nvcc ]] && found="$(nvcc_of "$d") in $d" && break; done
    echo "no CUDA 12 compiler (nvcc found: $found)"
    [[ ${F2G_INSTALL_CUDA12:-0} == 1 ]] || die "need nvcc 12.x to compile the extensions (PyTorch 2.4.0 is a CUDA 12.4 build; found: $found). Install the CUDA 12.4 toolkit and set CUDA_HOME, or rerun with F2G_INSTALL_CUDA12=1 (root, apt: installs nvcc 12.x from NVIDIA's repository)."
    install_cuda12
  fi
  export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
  nvcc_version=$(nvcc_of "$CUDA_HOME")
  echo "nvcc $nvcc_version in $CUDA_HOME"
  [[ $nvcc_version == 12.4 ]] || echo "note: tested with CUDA 12.4; $nvcc_version should work (same major version)"
}

if find_cuda12; then echo "nvcc $(nvcc_of "$CUDA_HOME") in $CUDA_HOME"; else echo "no CUDA 12 compiler yet (needed only if the extensions must be compiled: step 2)"; fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sed -n 1p)}"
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
  ensure_cuda12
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

# --------------------------------------------------------------------------- 4b. TensorRT (optional)
if [[ ${F2G_TENSORRT:-0} == 1 ]]; then
  step "4b. TensorRT (for --radio-backend tensorrt)"
  # TensorRT 10.3 matches the PyTorch 2.4 / CUDA 12.4 generation; any 10.x for CUDA 12 also works
  # onnxruntime (CPU): checks that the ONNX export of RADIO matches PyTorch before TensorRT builds from it
  "$PY" -m pip install -q "tensorrt-cu12>=10.3,<10.4" onnx "onnxruntime>=1.20" || "$PY" -m pip install -q "tensorrt-cu12>=10,<11" onnx "onnxruntime>=1.20"
  "$PY" -c "import tensorrt, onnx, onnxruntime; print('TensorRT', tensorrt.__version__, '| onnx', onnx.__version__, '| onnxruntime', onnxruntime.__version__)"
fi

# Environment for later shells: source models/F2G-Pose/f2g_env.sh
cat > f2g_env.sh <<EOF
# Generated by scripts/install_f2g.sh
export CUDA_HOME="${CUDA_HOME:-}"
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
