#!/bin/bash
# Runs on YOUR LAPTOP. Adds the dense matcher (RoMa) to the HPC env, which has no internet:
# romatch + the two small packages its matching path imports (einops, loguru), installed WITHOUT their
# optional dependencies (albumentations, poselib, h5py are only used for training / benchmarks).
# The weights in weights/dense/ go up with `bash slurm/laptop.sh push`.
#   bash slurm/add_dense_env.sh
set -euo pipefail
WH=$(cd "$(dirname "$0")/../.." && pwd)/hpc_wheelhouse_dense
mkdir -p "$WH"
python3 -m pip download --no-deps --only-binary=:all: --python-version 3.12 --platform manylinux2014_x86_64 \
    --platform any -d "$WH" romatch==0.1.2 einops loguru
ls -1 "$WH"
ssh hpc 'mkdir -p ~/nikhil_hp3/wheelhouse_dense'
rsync -a -e ssh "$WH/" hpc:nikhil_hp3/wheelhouse_dense/
ssh hpc 'bash -c "set +u; module load anaconda3-2024 >/dev/null 2>&1; source ~/nikhil_hp3/env_hp3_nikhil/bin/activate && python -m pip install -q --no-index --no-deps ~/nikhil_hp3/wheelhouse_dense/*.whl && python -m pip list 2>/dev/null | grep -iE \"romatch|einops|loguru\""'
echo "dense matcher packages installed on the HPC"
