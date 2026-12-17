#!/usr/bin/env bash
# Install or update the LunarLearn environment on a GPU pod.
#
# Works on RunPod or any Linux host with an NVIDIA driver for CUDA 12. Do not
# run it by hand on the local machine: `python scripts/remote_gpu.py setup`
# first mirrors the working tree to $ROOT/LunarLearn and then runs this script
# there. Safe to run again: finished steps are skipped and packages upgraded.
#
# Everything lives under $ROOT, the pod's persistent volume, because the
# container disk is reset when the pod stops.
set -euo pipefail

ROOT="${1:-/workspace}"
CONDA="$ROOT/miniforge3"
ENV_NAME=lunarlearn
ENV_FILE="$ROOT/lunarlearn-env.sh"
MIRROR="$ROOT/LunarLearn"

mkdir -p "$ROOT/cache/datasets" "$ROOT/cache/cupy" "$ROOT/cache/pip" "$ROOT/runs"
export PIP_CACHE_DIR="$ROOT/cache/pip"

# Miniforge uses conda-forge by default, so no channel terms have to be accepted.
if [ ! -x "$CONDA/bin/conda" ]; then
  echo "== Installing Miniforge into $CONDA"
  curl -fsSL -o /tmp/miniforge.sh \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$CONDA"
  rm -f /tmp/miniforge.sh
fi
if [ ! -x "$CONDA/envs/$ENV_NAME/bin/python" ]; then
  echo "== Creating conda environment $ENV_NAME (Python 3.12)"
  "$CONDA/bin/conda" create -y -n "$ENV_NAME" python=3.12
fi
PY="$CONDA/envs/$ENV_NAME/bin/python"

echo "== Installing packages"
"$PY" -m pip install --upgrade pip
# The same order and sources as on the local machine (AGENTS.md section 4):
# CPU-only PyTorch first (a test oracle only), then CuPy with the CUDA
# libraries from pip, so the pod image does not need a CUDA toolkit.
"$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install "cupy-cuda12x[ctk]" "cuda-toolkit[nvjitlink]==12.6.2"
"$PY" -m pip install -e "$MIRROR[dev]"

# remote_gpu.py sources this file before every command.
cat > "$ENV_FILE" <<EOF
# Written by scripts/remote_gpu_setup.sh. Loaded before every remote command.
export PATH="$CONDA/envs/$ENV_NAME/bin:\$PATH"
export MYML_DATA="$ROOT/cache/datasets"
export CUPY_CACHE_DIR="$ROOT/cache/cupy"
export PIP_CACHE_DIR="$ROOT/cache/pip"
# CuPy keeps TF32 off by default. State it, so float32 results match the local GPU.
export CUPY_TF32=0
# Flush prints at once, so logs of background runs show progress.
export PYTHONUNBUFFERED=1
EOF

echo "== Setup finished. Check it with: python scripts/remote_gpu.py check"
