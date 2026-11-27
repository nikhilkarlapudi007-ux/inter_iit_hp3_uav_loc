#!/bin/bash
# Runs on YOUR LAPTOP. The HPC has no internet, so the laptop downloads every Python package
# (Linux x86_64 wheels for the HPC's Python version) and copies them to ~/nikhil_hp3/wheelhouse.
#   bash slurm/make_wheelhouse.sh
# Then on the HPC: bash ~/nikhil_hp3/code/slurm/setup_env_offline.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
WH=$(cd "$HERE/.." && pwd)/hpc_wheelhouse
PIP=${PIP:-python3 -m pip}

PYVER=$(ssh hpc 'set +u; module load anaconda3-2024 >/dev/null 2>&1; source /home/apps/compilers/anaconda3/2024/bin/activate >/dev/null 2>&1; python -c "import sys; print(f\"{sys.version_info[0]}.{sys.version_info[1]}\")"' 2>/dev/null | tail -1)
[[ "$PYVER" =~ ^3\.[0-9]+$ ]] || { echo "could not read the HPC python version (got '$PYVER')"; exit 1; }
TAG=cp${PYVER/./}
echo "HPC python $PYVER -> downloading $TAG Linux wheels into $WH"
mkdir -p "$WH"
echo "$PYVER" > "$WH/PYVER"

PLAT=(--platform manylinux_2_28_x86_64 --platform manylinux_2_27_x86_64 --platform manylinux_2_17_x86_64
      --platform manylinux2014_x86_64 --platform manylinux1_x86_64 --platform linux_x86_64)
COMMON=(--only-binary=:all: --python-version "$PYVER" --implementation cp --abi "$TAG" --abi abi3 --abi none "${PLAT[@]}" -d "$WH")

# everything, torch pinned to 2.6.0 (CUDA 12.4 build) - about 3.5 GB
$PIP download "${COMMON[@]}" -r "$HERE/slurm/requirements_hpc.txt" -r "$HERE/slurm/requirements_hpc_linux.txt"

echo "downloaded $(ls "$WH" | wc -l | tr -d ' ') files, $(du -sh "$WH" | cut -f1)"
ssh hpc 'mkdir -p ~/nikhil_hp3/wheelhouse'
rsync -a -e ssh "$WH/" hpc:nikhil_hp3/wheelhouse/
echo "copied to hpc:~/nikhil_hp3/wheelhouse"
