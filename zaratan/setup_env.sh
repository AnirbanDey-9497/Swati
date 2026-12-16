#!/bin/bash
# One-time setup on a Zaratan LOGIN node. Uses no GPU and no SUs. Takes ~10 minutes.
# Survives a dropped connection if started as:   nohup bash setup_env.sh > setup.log 2>&1 &
set -eo pipefail
cd "$(dirname "$0")"
module load python 2>/dev/null || module load python3 2>/dev/null || true
# Zaratan's python module points PYTHONPATH at the cluster's own packages (including an old pip),
# which would override this environment. Clear it so the environment only sees its own packages.
unset PYTHONPATH PYTHONHOME
rm -rf swati_env                                   # start clean if an earlier attempt failed
python3 -m venv swati_env
echo 'unset PYTHONPATH PYTHONHOME' >> swati_env/bin/activate   # keep it clean every time it is activated
source swati_env/bin/activate
python -m pip install --upgrade pip                # always "python -m pip": uses this environment's pip
python -m pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cu124   # CUDA 12.4 builds: older drivers OK
# CuPy WITHOUT [ctk]: it uses the CUDA 12.4 compiler library (NVRTC) PyTorch just installed,
# so the flag kernel is built for the same CUDA version as PyTorch.
python -m pip install cupy-cuda12x
if ! python flag_pingpong.py --compile-only; then
  echo "CuPy could not find NVRTC; trying the cluster's CUDA module"
  module load cuda 2>/dev/null && echo 'module load cuda 2>/dev/null' >> swati_env/bin/activate
  python flag_pingpong.py --compile-only || { echo "SETUP FAILED: NVRTC not found. Send this output to Claude."; exit 1; }
fi
python -c "import torch, cupy; print('torch', torch.__version__, '| cupy', cupy.__version__)"
echo "Setup done. Next: bash preflight.sh"
