#!/bin/bash
# ONE-TIME, on the HPC login node (no internet needed): makes the Python env from the wheels that
# slurm/make_wheelhouse.sh copied to ~/nikhil_hp3/wheelhouse. Only venv + pip, no project code.
#   bash ~/nikhil_hp3/code/slurm/setup_env_offline.sh
set -eo pipefail
HP3=$HOME/nikhil_hp3
ENV=$HP3/env_hp3_nikhil
WH=$HP3/wheelhouse
module load anaconda3-2024
source /home/apps/compilers/anaconda3/2024/bin/activate
[ -d "$WH" ] || { echo "no $WH: run 'bash slurm/make_wheelhouse.sh' on the laptop first"; exit 1; }
echo "base python: $(python --version)   wheels for: $(cat "$WH/PYVER")"
[ -x "$ENV/bin/python" ] || python -m venv "$ENV"
source "$ENV/bin/activate"
PIPI="python -m pip install --no-index --find-links $WH"
$PIPI -r "$HP3/code/slurm/requirements_hpc.txt"
python -m pip freeze > "$HP3/pip_freeze_hp3_nikhil.txt"
echo "DONE. Env ready at $ENV. Versions saved to $HP3/pip_freeze_hp3_nikhil.txt"
