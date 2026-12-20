#!/bin/bash
# Run ONCE, as a SLURM job (UHEM does not allow work on the login node):  sbatch hpc/setup_job.slurm
# Builds the two Python environments at the same paths the pipeline expects (.venv and external/otps-venv),
# with the Mac's Python versions and package pins, and compiles the two CCC engines for Linux.
# Needs internet (PyPI, GitHub, conda-forge). Re-running is safe: finished parts are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
module load gcc 2>/dev/null || true          # if the default g++ is too old; harmless otherwise

# --- conda (Miniforge) in $HOME if none is available: gives exact Python versions without root
if ! command -v conda >/dev/null 2>&1; then
  # a Miniforge install that was interrupted leaves a folder without a working conda: start that one again
  if [ -d "$HOME/miniforge3" ] && ! "$HOME/miniforge3/bin/conda" --version >/dev/null 2>&1; then
    echo "removing an incomplete Miniforge install"; rm -rf "$HOME/miniforge3"
  fi
  if [ ! -x "$HOME/miniforge3/bin/conda" ]; then
    curl -L -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh
    bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
  fi
  export PATH="$HOME/miniforge3/bin:$PATH"
fi

# --- main environment (.venv), Python 3.13 as on the Mac
[ -x .venv/bin/python ] || conda create -y -p "$ROOT/.venv" python=3.13.1
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r hpc/requirements_main.txt
.venv/bin/pip install "pyRadMC[warp] @ git+https://github.com/e0404/pyRadMC.git@acdd432"

# --- OpenTPS environment (external/otps-venv), Python 3.12 (OpenTPS does not run on 3.13)
[ -x external/otps-venv/bin/python ] || conda create -y -p "$ROOT/external/otps-venv" python=3.12.5
external/otps-venv/bin/pip install --upgrade pip
external/otps-venv/bin/pip install -r hpc/requirements_otps.txt
external/otps-venv/bin/pip install --no-deps -e external/opentps/opentps_core

# --- CCC engines, same sources and flags as on the Mac (clang++ -O2 there, g++ -O2 here)
for d in external/ccc_build external/ccc_tuned; do
  g++ -O2 -I"$d/shim" -w "$d"/*.cpp -o "$d/CCC_DoseEngine"
done

# --- checks
.venv/bin/python -c "import numpy, scipy, h5py, pyRadPlan, portpy, pydicom, SimpleITK, openpyxl; print('main env ok')"
.venv/bin/python -c "import pyradmc, warp; warp.init(); print('pyRadMC + Warp ok')"
external/otps-venv/bin/python -c "import opentps.core; print('OpenTPS env ok')"
file external/ccc_build/CCC_DoseEngine external/ccc_tuned/CCC_DoseEngine
.venv/bin/python -c "import cv2" 2>/dev/null || echo "NOTE: cv2 import failed (no libGL on the cluster): run  .venv/bin/pip install opencv-python-headless  and retry"
echo "setup done"
