#!/bin/bash
# Round 5 (docs/CHANGES_AND_RESULTS.md): generalisation and final-data readiness. Only submits.
#  1. Dahisar frames + the Airbus Pleiades Neo 6-band image (the final's reference type; all 500 Dahisar
#     frames lie inside it). Three maps from different bands: RGB mean (default), NIR (band 4), RGB+NIR.
#     v6b and v7.1 on RGB; v7.1 on NIR and RGB+NIR. Each Set A + Set B.
#  2. Night proxy: Pokhran with every thermal frame brightness-inverted, v7.1 (normal v7.1 = round 4 r4_win).
#   bash ~/nikhil_hp3/code/slurm/submit_round5.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
W=code/slurm/workers
DD=$HOME/provided_datasets/dahiser; DIMG=$DD/images; DMETA=$DIMG/metadata.csv
PD=$HOME/provided_datasets/pokhran; PIMG=$PD/images; PMETA=$PIMG/metadata.csv
V71=configs/pipeline_config_v7_1.yaml; V6=configs/pipeline_config_v6b.yaml
declare -A BANDSET=( [dahiser_rgb]="1,2,3" [dahiser_nir]="4" [dahiser_rgbn]="1,2,3,4" )
declare -A PREP
for m in dahiser_rgb dahiser_nir dahiser_rgbn; do
  if [ -f "$HOME/nikhil_hp3/maps/$m/mosaic_1m_dinov2_4650.npz" ]; then echo "map $m already built"; PREP[$m]=""; continue; fi
  jc=$(sbatch --parsable --export=ALL,BANDS=${BANDSET[$m]} $W/prepare_map_cpu.sbatch $m "$DD/small_sat_area")
  jg=$(sbatch --parsable --dependency=afterok:$jc --export=ALL,BANDS=${BANDSET[$m]} $W/prepare_map.sbatch $m "$DD/small_sat_area")
  echo "map $m (bands ${BANDSET[$m]}): CPU job $jc, GPU job $jg"; PREP[$m]="--dependency=afterok:$jg"
done
R=r5_$TAG; deps=""; dspec=""
run() {   # name map config extra...
  local name=$1 map=$2 cfg=$3; shift 3
  local dep=${PREP[$map]:-}
  for s in A B; do
    local st=0; [ $s = B ] && st=1
    j=$(sbatch --parsable $dep --export=ALL,CONFIG=$cfg $W/bench.sbatch ${R}_${name}_$s $map "$IMG" "$META" --start $st --every 2 "$@")
    deps="$deps:$j"
  done
  echo "$name: Set A + B submitted"
}
IMG=$DIMG; META=$DMETA
run d_v6b_rgb dahiser_rgb $V6
run d_v71_rgb dahiser_rgb $V71
run d_v71_nir dahiser_nir $V71
run d_v71_rgbn dahiser_rgbn $V71
for n in d_v6b_rgb d_v71_rgb d_v71_nir d_v71_rgbn; do dspec="$dspec $n=runs/${R}_${n}_A/bench.csv,runs/${R}_${n}_B/bench.csv"; done
IMG=$PIMG; META=$PMETA; PREP[pokhran]=""
run p_v71_night pokhran $V71 --invert-thermal
W4=pokhran_r4_1127_1912_r4_win
pspec="v71_day=runs/${W4}_A/bench.csv,runs/${W4}_B/bench.csv v71_night_proxy=runs/${R}_p_v71_night_A/bench.csv,runs/${R}_p_v71_night_B/bench.csv"
jc=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_dahiser $dspec)
jp=$(sbatch --parsable --dependency=afterany$deps $W/compare.sbatch ${R}_night $pspec)
echo "comparison tables: jobs $jc, $jp -> runs/${R}_dahiser_compare.txt, runs/${R}_night_compare.txt"
echo "tag: $TAG"
