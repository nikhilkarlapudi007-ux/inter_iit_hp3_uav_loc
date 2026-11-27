#!/bin/bash
#SBATCH --job-name=hp3_compare
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# Comparison table of several runs: sbatch compare.sbatch <NAME> label=runs/x/bench.csv,runs/y/bench.csv ...
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
NAME=${1:?name}; shift
SPECS=(); for s in "$@"; do SPECS+=("${s//runs\//$HP3/runs/}"); done
python scripts/compare_runs_table.py "${SPECS[@]}" | tee "$HP3/runs/${NAME}_compare.txt"
echo "COMPARE FINISHED"
