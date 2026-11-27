#!/bin/bash
# Runs on YOUR LAPTOP (not the HPC). Needs the "hpc" entry in ~/.ssh/config (docs/HPC_RUNBOOK.md, step 1).
#   bash slurm/laptop.sh push    # copy this code to the HPC (~/nikhil_hp3/code)
#   bash slurm/laptop.sh pull    # copy all run results back to ../hpc_results (next to this folder)
#   bash slurm/laptop.sh status  # your jobs in the queue + the last lines of the newest logs
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
RESULTS=$(cd "$HERE/.." && pwd)/hpc_results
case "${1:-}" in
  push)
    (cd "$HERE" && echo "$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src scripts configs slurm || echo '+uncommitted') $(git branch --show-current)") > "$HERE/COMMIT"
    rsync -az -e ssh --exclude .git --exclude '__pycache__' --exclude '*.pyc' --exclude dump \
          --exclude runs --exclude hpc_results --exclude '.DS_Store' "$HERE/" hpc:nikhil_hp3/code/
    ssh hpc 'mkdir -p ~/nikhil_hp3/shell_outputs/out ~/nikhil_hp3/shell_outputs/err ~/nikhil_hp3/maps ~/nikhil_hp3/runs'
    echo "pushed $(cat "$HERE/COMMIT")" ;;
  pull)
    mkdir -p "$RESULTS"
    rsync -az -e ssh hpc:nikhil_hp3/runs/ "$RESULTS/runs/"
    rsync -az -e ssh hpc:nikhil_hp3/shell_outputs/ "$RESULTS/shell_outputs/"
    echo "results in $RESULTS" ;;
  status)
    ssh hpc 'echo "--- partitions (nodes per state)"; sinfo -p gpu,standard -o "%10P %6D %T"; echo "--- my jobs (START_TIME = SLURM estimate when pending)"; squeue --me -o "%.8i %.9P %.14j %.2t %.10M %.20S %R"; echo; cd "$(readlink -f ~/nikhil_hp3)/shell_outputs/out" 2>/dev/null && for f in $(ls -t | head -3); do echo "== $f"; tail -5 "$f"; done' 2>&1 | grep -v -e "post-quantum" -e "store now" -e "openssh.com/pq" ;;
  *) echo "usage: bash slurm/laptop.sh push | pull | status"; exit 1 ;;
esac
