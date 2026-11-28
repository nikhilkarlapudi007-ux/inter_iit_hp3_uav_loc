#!/bin/bash
# Round 5b (docs/CHANGES_AND_RESULTS.md): the band test again, with correct maps. Only submits.
# Round 5's 'dahiser_rgb' and 'dahiser_rgbn' maps were both band 1 (red) only (sbatch --export split
# BANDS=1,2,3 on the commas). 'dahiser_nir' (band 4) was right. New maps:
#   dahiser_rgbmean  default build (mean of bands 1-3 = what an unlabelled multi-band raster gets)
#   dahiser_rgbn4    mean of bands 1-4
# v7.1 on each, Set A + B; table with the round 5 red-band and NIR runs.
#   bash ~/nikhil_hp3/code/slurm/submit_round5b.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
W=code/slurm/workers
DD=$HOME/provided_datasets/dahiser; DI=$DD/images
V71=configs/pipeline_config_v7_1.yaml
grep -q 'BANDS=${3:-' $W/prepare_map_cpu.sbatch || { echo "old prepare worker on the HPC: push first"; exit 1; }
declare -A BANDSET=( [dahiser_rgbmean]="" [dahiser_rgbn4]="1,2,3,4" )
declare -A PREP
for m in dahiser_rgbmean dahiser_rgbn4; do
  if [ -f "maps/$m/mosaic_1m_dinov2_4650.npz" ]; then echo "map $m already built"; PREP[$m]=""; continue; fi
  jc=$(sbatch --parsable $W/prepare_map_cpu.sbatch $m "$DD/small_sat_area" ${BANDSET[$m]})
  jg=$(sbatch --parsable --dependency=afterok:$jc $W/prepare_map.sbatch $m "$DD/small_sat_area" ${BANDSET[$m]})
  echo "map $m (bands ${BANDSET[$m]:-default 1-3}): CPU job $jc, GPU job $jg"; PREP[$m]="--dependency=afterok:$jg"
done
R=r5b_$TAG; deps=""
for m in dahiser_rgbmean dahiser_rgbn4; do
  for s in A B; do
    st=0; [ $s = B ] && st=1
    j=$(sbatch --parsable ${PREP[$m]} --export=ALL,CONFIG=$V71 $W/bench.sbatch ${R}_${m}_$s $m "$DI" "$DI/metadata.csv" --start $st --every 2)
    deps="$deps:$j"
  done
  echo "$m: Set A + B submitted"
done
D5=r5_1128_1657
spec="v71_red=runs/${D5}_d_v71_rgb_A/bench.csv,runs/${D5}_d_v71_rgb_B/bench.csv v71_nir=runs/${D5}_d_v71_nir_A/bench.csv,runs/${D5}_d_v71_nir_B/bench.csv"
for m in dahiser_rgbmean dahiser_rgbn4; do spec="$spec v71_${m#dahiser_}=runs/${R}_${m}_A/bench.csv,runs/${R}_${m}_B/bench.csv"; done
jc=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_bands $spec)
echo "table: job $jc -> runs/${R}_bands_compare.txt   (check the prep logs say 'bands [1, 2, 3]' / '[1, 2, 3, 4]')"
