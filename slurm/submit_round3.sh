#!/bin/bash
# Round 3 on Pokhran (docs/POKHRAN_ANALYSIS.md): decision-changing candidates for v7, each on Set A + Set B,
# all submitted at once (independent jobs), then one comparison table.
#   v7p        v6b + position from the camera-pose fit (E1 winner, pose_answer=p05_in)
#   v7p_up3    v7p + SuperPoint on the 3x upscaled image (E2: recovers group B frames at altitude)
#   v7p_blur1  v7p + 1 px blur of the satellite render (E2: more inliers, fewer decoys)
#   bash ~/nikhil_hp3/code/slurm/submit_round3.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
BASE_A=${BASE_A:-pokhran_v6b_1127_0538_A}; BASE_B=${BASE_B:-pokhran_v6b_1127_0538_B}
DS=$HOME/provided_datasets/pokhran; IMG=$DS/images; META=$IMG/metadata.csv
W=code/slurm/workers; R=pokhran_r3_$TAG
POSE="hybrid.satwarp.pose_answer=p05_in"
declare -A SETS=( [v7p]="$POSE" [v7p_up3]="$POSE hybrid.satwarp.upscale=3.0" [v7p_blur1]="$POSE hybrid.satwarp.render_blur_px=1.0" )
deps=""; spec="v6b=runs/$BASE_A/bench.csv,runs/$BASE_B/bench.csv"
for name in v7p v7p_up3 v7p_blur1; do
  ja=$(sbatch --parsable $W/bench.sbatch ${R}_${name}_A pokhran "$IMG" "$META" --start 0 --every 2 --set ${SETS[$name]})
  jb=$(sbatch --parsable $W/bench.sbatch ${R}_${name}_B pokhran "$IMG" "$META" --start 1 --every 2 --set ${SETS[$name]})
  echo "$name: Set A job $ja, Set B job $jb"
  deps="$deps:$ja:$jb"; spec="$spec $name=runs/${R}_${name}_A/bench.csv,runs/${R}_${name}_B/bench.csv"
done
jc=$(sbatch --parsable --dependency=afterok$deps $W/compare.sbatch "$R" $spec)
echo "comparison table: job $jc -> runs/${R}_compare.txt"
echo "tag: $TAG"
