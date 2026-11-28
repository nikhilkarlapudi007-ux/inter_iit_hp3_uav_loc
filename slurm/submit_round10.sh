#!/bin/bash
# Round 10 (docs/CHANGES_AND_RESULTS.md): v7.4 candidate = v7.3 + the teammate's MIND pass (v8), on Pokhran and
# Dahisar (Airbus RGB mean), Set A + B, 30 s plan on. Builds the MIND caches first. Only submits.
#   bash ~/nikhil_hp3/code/slurm/submit_round10.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
W=code/slurm/workers
PI=$HOME/provided_datasets/pokhran/images; DI=$HOME/provided_datasets/dahiser/images
V74=configs/pipeline_config_v7_4_candidate.yaml
[ -f code/$V74 ] || { echo "missing code/$V74: push first"; exit 1; }
grep -q "_branch_mind" code/src/geoloc/lg_localizer.py || { echo "HPC code has no MIND pass: push first"; exit 1; }
R=r10_$TAG; deps=""
declare -A DEP
for m in pokhran dahiser_rgbmean; do
  if [ -f maps/$m/mosaic_1m_mind_2m_6.json ]; then DEP[$m]=""; echo "MIND cache $m: already built"; continue; fi
  j=$(sbatch --parsable $W/build_mind_cache.sbatch $m); DEP[$m]="--dependency=afterok:$j"; echo "MIND cache $m: job $j"
done
for spec in "p pokhran $PI" "d dahiser_rgbmean $DI"; do
  set -- $spec; n=$1; m=$2; img=$3
  for s in A B; do
    st=0; [ $s = B ] && st=1
    j=$(sbatch --parsable ${DEP[$m]} --export=ALL,CONFIG=$V74 $W/bench.sbatch ${R}_${n}_mind_$s $m "$img" "$img/metadata.csv" --start $st --every 2)
    deps="$deps:$j"
  done
  echo "$n ($m): Set A + B submitted"
done
P7=r7_1128_1943_p_ramp; D8=r8_1128_2318_dahiser_rgbmean
jp=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_pokhran v73=runs/${P7}_A/bench.csv,runs/${P7}_B/bench.csv v74_mind=runs/${R}_p_mind_A/bench.csv,runs/${R}_p_mind_B/bench.csv)
jd=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_dahiser v73=runs/${D8}_A/bench.csv,runs/${D8}_B/bench.csv v74_mind=runs/${R}_d_mind_A/bench.csv,runs/${R}_d_mind_B/bench.csv)
echo "tables: jobs $jp, $jd -> runs/${R}_pokhran_compare.txt, runs/${R}_dahiser_compare.txt"
echo "tag: $TAG"
