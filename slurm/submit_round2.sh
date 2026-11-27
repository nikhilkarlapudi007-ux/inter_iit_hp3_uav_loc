#!/bin/bash
# Round 2 on Pokhran (docs/POKHRAN_ANALYSIS.md). Only submits; independent jobs, all at once:
#   E1  Set A + Set B with the pose variants recorded next to the v6b answer (decisions unchanged,
#       so the same run also reproduces the baseline), then scripts/pose_report.py (fit A, confirm B)
#   E2  matcher-variant probe on all frames >= 600 m (+ 60 lower ones), decoys from the round-1 runs
#   bash ~/nikhil_hp3/code/slurm/submit_round2.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
BASE_A=${BASE_A:-pokhran_v6b_1127_0538_A}; BASE_B=${BASE_B:-pokhran_v6b_1127_0538_B}
DS=$HOME/provided_datasets/pokhran
IMG=$DS/images; META=$IMG/metadata.csv
W=code/slurm/workers
R=pokhran_r2_$TAG
ja=$(sbatch --parsable $W/bench.sbatch ${R}_poseA pokhran "$IMG" "$META" --start 0 --every 2 --set hybrid.satwarp.pose_record=true)
jb=$(sbatch --parsable $W/bench.sbatch ${R}_poseB pokhran "$IMG" "$META" --start 1 --every 2 --set hybrid.satwarp.pose_record=true)
echo "E1 pose record, Set A  job $ja"; echo "E1 pose record, Set B  job $jb"
jp=$(sbatch --parsable $W/probe.sbatch ${R}_probe pokhran "$IMG" "$META" $BASE_A $BASE_B)
echo "E2 matcher probe       job $jp"
jr=$(sbatch --parsable --dependency=afterok:$ja:$jb $W/pose_report.sbatch ${R}_poseA ${R}_poseB)
echo "E1 report              job $jr"
echo "tag: $TAG"
