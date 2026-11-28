#!/bin/bash
# Round 11 (docs/CHANGES_AND_RESULTS.md): multi-scale coarse search against terrain / altitude errors. Only submits.
# Round 9: with the altitude 15 % off, the coarse search misses the truth (MISS_COARSE 60 -> 670-700 lost points)
# while satwarp measures the scale error correctly. Test: localizer.coarse_alt_scales [1.0] -> [0.87, 1.0, 1.15]
# (extra-scale peaks feed satwarp's list only; tiles, v2 and gates keep the nominal list), on Pokhran Set A + B:
#   normal altitude (no harm?), altitude x0.85 and x1.15 (recovery?), clock x6 (time cost on slow hardware?).
#   bash ~/nikhil_hp3/code/slurm/submit_round11.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
W=code/slurm/workers; PI=$HOME/provided_datasets/pokhran/images
V73=configs/pipeline_config_v7_3.yaml
MS="coarse_alt_scales=[0.87,1.0,1.15]"
R=r11_$TAG
for spec in "ms_normal|" "ms_alt085|--alt-scale 0.85" "ms_alt115|--alt-scale 1.15" "ms_clock6|--clock-scale 6"; do
  name=${spec%%|*}; extra=${spec#*|}
  for s in A B; do
    st=0; [ $s = B ] && st=1
    j=$(sbatch --parsable --export=ALL,CONFIG=$V73 $W/bench.sbatch ${R}_p_${name}_$s pokhran "$PI" "$PI/metadata.csv" --start $st --every 2 --set "$MS" $extra)
    echo "${R}_p_${name}_$s: job $j"
  done
done
echo "tag: $TAG   baselines: r7_1128_1943_p_ramp (normal), r9_1129_0026_p_{alt085,alt115,clock6}"
