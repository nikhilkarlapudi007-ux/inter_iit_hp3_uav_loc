#!/bin/bash
# Round 12 (docs/CHANGES_AND_RESULTS.md): v7.5 candidate (cheaper multi-scale coarse + v2 time check), Pokhran Set A
# only (4 jobs, HPC fair use): normal, altitude x0.85 / x1.15, clock x6. Baselines: round 11 (full grid) and v7.3.
#   bash ~/nikhil_hp3/code/slurm/submit_round12.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
W=code/slurm/workers; PI=$HOME/provided_datasets/pokhran/images
V75=configs/pipeline_config_v7_5_candidate.yaml
[ -f code/$V75 ] || { echo "missing code/$V75: push first"; exit 1; }
grep -q coarse_scales_yaw0_only code/src/geoloc/localizer.py || { echo "HPC code too old: push first"; exit 1; }
R=r12_$TAG
for spec in "normal|" "alt085|--alt-scale 0.85" "alt115|--alt-scale 1.15" "clock6|--clock-scale 6"; do
  name=${spec%%|*}; extra=${spec#*|}
  j=$(sbatch --parsable --export=ALL,CONFIG=$V75 $W/bench.sbatch ${R}_p_v75_${name}_A pokhran "$PI" "$PI/metadata.csv" --start 0 --every 2 $extra)
  echo "${R}_p_v75_${name}_A: job $j"
done
echo "tag: $TAG"
