#!/bin/bash
# Round 7 (docs/CHANGES_AND_RESULTS.md): render blur by altitude. Only submits.
# Round 5 showed v7.1 below v6b on Dahisar (all frames 100-351 m), losing frames < 150 m to the 1 px render blur.
#   blur0 = v7.1 with no render blur      (what the blur gives / takes on each dataset)
#   ramp  = v7.2 candidate: blur scaled by the satellite shrink factor (configs/pipeline_config_v7_2_candidate.yaml)
# On Dahisar (Airbus RGB map) and Pokhran, each Set A + Set B. Baselines already exist:
#   v7.1 Pokhran = pokhran_r4_1127_1912_r4_win, v6b / v7.1 Dahisar = r5_1128_1657_d_*.
#   bash ~/nikhil_hp3/code/slurm/submit_round7.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
W=code/slurm/workers
DI=$HOME/provided_datasets/dahiser/images; PI=$HOME/provided_datasets/pokhran/images
V71=configs/pipeline_config_v7_1.yaml; V72=configs/pipeline_config_v7_2_candidate.yaml
for f in code/$V71 code/$V72 maps/dahiser_rgb/mosaic_0.5m.tif maps/pokhran/mosaic_0.5m.tif; do
  [ -e "$f" ] || { echo "missing $f (laptop: bash slurm/laptop.sh push)"; exit 1; }
done
grep -q render_blur_ramp code/src/geoloc/satwarp.py || { echo "code on the HPC has no render_blur_ramp: push first"; exit 1; }
R=r7_$TAG; deps=""
run() {   # name map images config extra...
  local name=$1 map=$2 img=$3 cfg=$4; shift 4
  for s in A B; do
    local st=0; [ $s = B ] && st=1
    j=$(sbatch --parsable --export=ALL,CONFIG=$cfg $W/bench.sbatch ${R}_${name}_$s $map "$img" "$img/metadata.csv" \
          --start $st --every 2 "$@")
    deps="$deps:$j"
  done
  echo "$name: Set A + B submitted"
}
run d_blur0 dahiser_rgb $DI $V71 --set hybrid.satwarp.render_blur_px=0
run d_ramp  dahiser_rgb $DI $V72
run p_blur0 pokhran     $PI $V71 --set hybrid.satwarp.render_blur_px=0
run p_ramp  pokhran     $PI $V72
D5=r5_1128_1657; P4=pokhran_r4_1127_1912_r4_win
dspec="v6b=runs/${D5}_d_v6b_rgb_A/bench.csv,runs/${D5}_d_v6b_rgb_B/bench.csv v71=runs/${D5}_d_v71_rgb_A/bench.csv,runs/${D5}_d_v71_rgb_B/bench.csv"
pspec="v71=runs/${P4}_A/bench.csv,runs/${P4}_B/bench.csv"
for n in blur0 ramp; do
  dspec="$dspec v71_$n=runs/${R}_d_${n}_A/bench.csv,runs/${R}_d_${n}_B/bench.csv"
  pspec="$pspec v71_$n=runs/${R}_p_${n}_A/bench.csv,runs/${R}_p_${n}_B/bench.csv"
done
jd=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_dahiser $dspec)
jp=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_pokhran $pspec)
echo "tables: jobs $jd, $jp -> runs/${R}_dahiser_compare.txt, runs/${R}_pokhran_compare.txt"
echo "tag: $TAG   (a run killed by the node can be resubmitted with the same RUN_ID: it resumes)"
