#!/bin/bash
# Round 9 (docs/CHANGES_AND_RESULTS.md): stress tests of v7.3 for the two final-data risks Pokhran cannot show.
#  1. Jetson speed. --clock-scale K: the pipeline's clock runs K x fast, so every budget acts as on hardware K x
#     slower than the H100. An RTX 3050 laptop is ~3x slower than the H100 (v6b 10.8 s vs 3.6 s mean); the Orin NX
#     at 15 W is likely slower again -> K = 6 and 12 bracket it.
#  2. Hilly terrain. --alt-scale F: the pipeline sees altitude x F (ground above / below the take-off point by
#     (1 - F) x altitude); scoring uses the true altitude. F = 0.85 and 1.15.
# Pokhran, Set A + B, 30 s plan on. Baseline = round 7 v7.2 (v7.3 equals v7.2 on Pokhran: v2 never answers alone).
#   bash ~/nikhil_hp3/code/slurm/submit_round9.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
W=code/slurm/workers
PI=$HOME/provided_datasets/pokhran/images; DI=$HOME/provided_datasets/dahiser/images
V73=configs/pipeline_config_v7_3.yaml
[ -f code/$V73 ] || { echo "missing code/$V73: push first"; exit 1; }
grep -q -- "--clock-scale" code/scripts/dev_benchmark.py || { echo "old dev_benchmark on the HPC: push first"; exit 1; }
R=r9_$TAG; deps=""
run() {   # name map images extra...
  local name=$1 map=$2 img=$3; shift 3
  for s in A B; do
    local st=0; [ $s = B ] && st=1
    j=$(sbatch --parsable --export=ALL,CONFIG=$V73 $W/bench.sbatch ${R}_${name}_$s $map "$img" "$img/metadata.csv" --start $st --every 2 "$@")
    deps="$deps:$j"
  done
  echo "$name: Set A + B submitted"
}
run p_clock6  pokhran $PI --clock-scale 6
run p_clock12 pokhran $PI --clock-scale 12
run p_alt085  pokhran $PI --alt-scale 0.85
run p_alt115  pokhran $PI --alt-scale 1.15
run d_clock12 dahiser_rgbmean $DI --clock-scale 12
P7=r7_1128_1943_p_ramp; D8=r8_1128_2318_dahiser_rgbmean
pspec="v73=runs/${P7}_A/bench.csv,runs/${P7}_B/bench.csv"
for n in clock6 clock12 alt085 alt115; do pspec="$pspec v73_$n=runs/${R}_p_${n}_A/bench.csv,runs/${R}_p_${n}_B/bench.csv"; done
dspec="v73=runs/${D8}_A/bench.csv,runs/${D8}_B/bench.csv v73_clock12=runs/${R}_d_clock12_A/bench.csv,runs/${R}_d_clock12_B/bench.csv"
jp=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_pokhran $pspec)
jd=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_dahiser $dspec)
echo "tables: jobs $jp, $jd -> runs/${R}_pokhran_compare.txt, runs/${R}_dahiser_compare.txt"
echo "tag: $TAG   (a run killed by the node: resubmit the same RUN_ID, it resumes)"
