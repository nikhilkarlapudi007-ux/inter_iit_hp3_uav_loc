#!/bin/bash
# Round 4 on Pokhran (docs/POKHRAN_ANALYSIS.md section 8): high-altitude candidates on top of v7, each on
# Set A + Set B, all submitted at once, then one comparison table against v6b and v7 (round 3).
#   r4_novar    v7 without the second-look (variant) pass            -> what the current pass is worth
#   r4_up3      second look = SuperPoint at 3x                          (probe: recovers group-B frames)
#   r4_up3src1  second look = 3x + 1 source px per thermal px, 4 s      (uses spare time, declined frames only)
#   r4_win      v7 + Swin / DINOv2 windows up to 4650 m                  (E3: candidate list at altitude)
#   bash ~/nikhil_hp3/code/slurm/submit_round4.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
DS=$HOME/provided_datasets/pokhran; IMG=$DS/images; META=$IMG/metadata.csv
W=code/slurm/workers; R=pokhran_r4_$TAG
V6=pokhran_v6b_1127_0538; V7=pokhran_r3_1127_1620_v7p_blur1
deps=""; spec="v6b=runs/${V6}_A/bench.csv,runs/${V6}_B/bench.csv v7=runs/${V7}_A/bench.csv,runs/${V7}_B/bench.csv"
for name in r4_novar r4_up3 r4_up3src1 r4_win; do
  cfg=configs/exp/$name.yaml
  ja=$(sbatch --parsable --export=ALL,CONFIG=$cfg $W/bench.sbatch ${R}_${name}_A pokhran "$IMG" "$META" --start 0 --every 2)
  jb=$(sbatch --parsable --export=ALL,CONFIG=$cfg $W/bench.sbatch ${R}_${name}_B pokhran "$IMG" "$META" --start 1 --every 2)
  echo "$name: Set A job $ja, Set B job $jb"
  deps="$deps:$ja:$jb"; spec="$spec $name=runs/${R}_${name}_A/bench.csv,runs/${R}_${name}_B/bench.csv"
done
jc=$(sbatch --parsable --dependency=afterok$deps $W/compare.sbatch "$R" $spec)
echo "comparison table: job $jc -> runs/${R}_compare.txt"
echo "tag: $TAG"
