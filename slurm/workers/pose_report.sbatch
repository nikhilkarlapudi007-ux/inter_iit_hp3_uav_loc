#!/bin/bash
#SBATCH --job-name=hp3_pose_report
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# E1 report: pose variants chosen on the fit run, confirmed on the other.
#   cd ~/nikhil_hp3 && sbatch code/slurm/workers/pose_report.sbatch <fit RUN_ID> <confirm RUN_ID>
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
FIT=${1:?fit run id}; CONF=${2:?confirm run id}
python scripts/pose_report.py --fit "$HP3/runs/$FIT/bench.csv" --confirm "$HP3/runs/$CONF/bench.csv" | tee "$HP3/runs/$FIT/pose_report.txt"
echo "POSE_REPORT FINISHED"
