# Sourced by every worker. Refuses to run outside a SLURM allocation (workspace rule 2).
if [ -z "${SLURM_JOB_ID:-}" ]; then
  echo "ERROR: run this with sbatch, not directly (no SLURM_JOB_ID)." >&2
  exit 2
fi
set -euo pipefail
HP3=${HP3:-$HOME/nikhil_hp3}
CODE=$HP3/code
cd "$CODE"
# the site's conda activate hooks reference unset variables: relax 'set -u' around them
# conda's activate script also reads the job's own arguments ($1, $2 ...) and fails on them, so the
# arguments are hidden while it runs and restored afterwards
set +u
_JOB_ARGS=("$@"); set --
module load anaconda3-2024
source /home/apps/compilers/anaconda3/2024/bin/activate
source "$HP3/env_hp3_nikhil/bin/activate"     # venv made by slurm/setup_env_offline.sh (HPC has no internet)
set -- "${_JOB_ARGS[@]}"
set -u
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=torch
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MPLCONFIGDIR=$HP3/.mplcache
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date)"
echo "code: $CODE  commit: $(cat "$CODE/COMMIT" 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "no GPU visible"
