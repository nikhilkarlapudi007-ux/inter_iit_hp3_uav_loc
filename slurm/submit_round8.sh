#!/bin/bash
# Round 8 (docs/CHANGES_AND_RESULTS.md): v7.2 on the real Airbus band maps. Only submits.
# Round 7 compared v7.2 with v7.1 on the band-1 (red) Dahisar map; round 5b showed the real defaults (RGB mean,
# RGB+NIR) give more points but 2 / 1 wrong answers with v7.1. This run: v7.2 on both maps, Set A + B, with the
# 30 s plan on (our HPC default). The safety change "v2 alone only below 200 m" is scored offline from these runs
# (it changes only the final decision, not what the branches compute).
#   bash ~/nikhil_hp3/code/slurm/submit_round8.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
W=code/slurm/workers
DI=$HOME/provided_datasets/dahiser/images
V72=configs/pipeline_config_v7_2.yaml
for f in code/$V72 maps/dahiser_rgbmean/mosaic_1m_dinov2_4650.npz maps/dahiser_rgbn4/mosaic_1m_dinov2_4650.npz; do
  [ -e "$f" ] || { echo "missing $f (laptop: bash slurm/laptop.sh push)"; exit 1; }
done
grep -q TL_ARG $W/bench_body.sh || { echo "old bench worker on the HPC (no time-limit default): push first"; exit 1; }
R=r8_$TAG; deps=""
for m in dahiser_rgbmean dahiser_rgbn4; do
  for s in A B; do
    st=0; [ $s = B ] && st=1
    j=$(sbatch --parsable --export=ALL,CONFIG=$V72 $W/bench.sbatch ${R}_${m}_$s $m "$DI" "$DI/metadata.csv" --start $st --every 2)
    deps="$deps:$j"
  done
  echo "$m: Set A + B submitted"
done
B5=r5b_1128_2004
spec=""
for m in dahiser_rgbmean dahiser_rgbn4; do
  spec="$spec v71_${m#dahiser_}=runs/${B5}_${m}_A/bench.csv,runs/${B5}_${m}_B/bench.csv"
  spec="$spec v72_${m#dahiser_}=runs/${R}_${m}_A/bench.csv,runs/${R}_${m}_B/bench.csv"
done
jc=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_bands $spec)
echo "table: job $jc -> runs/${R}_bands_compare.txt"
echo "tag: $TAG   (a run killed by the node: resubmit the same RUN_ID, it resumes)"
