#!/bin/bash
# Submits (only submits) the full v6b baseline on Pokhran as a chain of SLURM jobs; each starts only
# if the previous one succeeded:
#   prepare CPU part (standard partition: mosaics + caches + unit tests)
#   -> prepare GPU part (window indices) -> smoke (5 frames) -> Set A + Set B (parallel) -> analysis A+B
#   bash ~/nikhil_hp3/code/slurm/submit_pokhran_baseline.sh [tag]     (tag default: date-time)
# Run IDs: pokhran_v6b_<tag>_{smoke,A,B}; analysis: runs/analysis_pokhran_v6b_<tag>_AB.
# SKIP_CPU=1 skips the CPU stage (map already built). Both prepare stages skip files already built,
# so re-submitting after a time-out continues where it stopped.
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
DS=$HOME/provided_datasets/pokhran
IMG=$DS/images; META=$IMG/metadata.csv
W=code/slurm/workers
R=pokhran_v6b_$TAG
MAP=$HOME/nikhil_hp3/maps/pokhran
dep=""
# map already complete (both mosaics, the largest caches and window indices)? then go straight to the tests
if [ -f "$MAP/mosaic_1m.tif" ] && [ -f "$MAP/mosaic_0.5m.tif" ] && [ -f "$MAP/mosaic_1m_cfog_2m_9.npy" ] \
   && [ -f "$MAP/mosaic_1m_swin_150.npz" ] && [ -f "$MAP/mosaic_1m_dinov2_4650.npz" ]; then
  echo "map pokhran already built: skipping both prepare jobs"
else
  if [ "${SKIP_CPU:-0}" != 1 ]; then
    j=$(sbatch --parsable $W/prepare_map_cpu.sbatch pokhran "$DS/sat_area"); echo "prepare CPU part job $j"; dep="--dependency=afterok:$j"
  fi
  j=$(sbatch --parsable $dep $W/prepare_map.sbatch pokhran "$DS/sat_area"); echo "prepare GPU part job $j"
  dep="--dependency=afterok:$j"
fi
j=$(sbatch --parsable $dep $W/bench.sbatch ${R}_smoke pokhran "$IMG" "$META" --limit 5)
echo "smoke (5 frames) job $j"
ja=$(sbatch --parsable --dependency=afterok:$j $W/bench.sbatch ${R}_A pokhran "$IMG" "$META" --start 0 --every 2)
jb=$(sbatch --parsable --dependency=afterok:$j $W/bench.sbatch ${R}_B pokhran "$IMG" "$META" --start 1 --every 2)
echo "Set A            job $ja"; echo "Set B            job $jb"
jn=$(sbatch --parsable --dependency=afterok:$ja:$jb $W/analyze.sbatch ${R}_AB pokhran "$IMG" "$META" ${R}_A ${R}_B)
echo "analysis A+B     job $jn"
echo "tag: $TAG   (watch: squeue --me)"
