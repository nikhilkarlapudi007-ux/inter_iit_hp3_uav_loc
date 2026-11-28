#!/bin/bash
# Round 6 (docs/CHANGES_AND_RESULTS.md): dense matcher probe. Only submits.
# MINIMA-RoMa vs SuperPoint + LightGlue at the true place, near it, and at the strongest wrong places, on every
# Pokhran frame >= 600 m (+ 60 lower frames as a "must not get worse" check). Needs slurm/add_dense_env.sh
# and the weights in code/weights/dense/ (bash slurm/laptop.sh push).
#   bash ~/nikhil_hp3/code/slurm/submit_round6.sh [tag]
set -euo pipefail
cd "$HOME/nikhil_hp3"
mkdir -p shell_outputs/out shell_outputs/err
TAG=${1:-$(date +%m%d_%H%M)}
PD=$HOME/provided_datasets/pokhran; IMG=$PD/images; META=$IMG/metadata.csv
W=code/slurm/workers
for f in minima_roma.pth dinov2_vitl14_pretrain.pth; do
  [ -f code/weights/dense/$f ] || { echo "missing code/weights/dense/$f: run 'bash slurm/laptop.sh push' on the laptop"; exit 1; }
done
B=pokhran_r4_1127_1912_r4_win          # v7.1 runs: the decoys are its strongest wrong candidates
j=$(sbatch --parsable $W/probe.sbatch r6_${TAG}_roma_probe pokhran "$IMG" "$META" ${B}_A ${B}_B -- \
      --variants base blur1 roma roma_blur1)
echo "dense matcher probe: job $j -> runs/r6_${TAG}_roma_probe/probe.csv (report at the end of its log)"
