#!/usr/bin/env bash
# One-time setup of the GPU worker on Linux (NVIDIA GPU). See setup_gpu_worker.ps1 for Windows.
set -euo pipefail
TRIPOSR_COMMIT=107cefdc244c39106fa830359024f6a2f1c78871
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}
cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$1"; }

step "Python 3.11 virtual environment (.venv-gpu)"
if [ ! -x .venv-gpu/bin/python ]; then
  if command -v uv >/dev/null; then uv venv -p 3.11 .venv-gpu
  else python3.11 -m venv .venv-gpu; fi
fi
PY=.venv-gpu/bin/python
$PY -m ensurepip --upgrade >/dev/null 2>&1 || true
$PY -m pip install --upgrade pip --quiet

step "torch 2.5.1 (CUDA 12.4)"
$PY -m pip install "torch==2.5.1" --index-url "$TORCH_INDEX"

step "Pinned worker dependencies"
$PY -m pip install -r gpu_worker/requirements-gpu.linux.lock.txt

step "TripoSR @ ${TRIPOSR_COMMIT:0:7}"
[ -d third_party/TripoSR/.git ] || git clone https://github.com/VAST-AI-Research/TripoSR third_party/TripoSR
git -C third_party/TripoSR fetch origin
git -C third_party/TripoSR checkout --quiet "$TRIPOSR_COMMIT"

step "GPU check"
$PY -m gpu_worker.metrics.gpu_check

printf '\nSetup complete. Next:\n  %s -m gpu_worker.generate_3d --input <photos> --output outputs/week02 --results-csv benchmarks/results/week02.csv\n' "$PY"
