#!/bin/bash
#SBATCH --job-name=hp3_prepare
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# Builds the map artefacts (1 m + 0.5 m mosaics, CFOG caches, Swin + DINOv2 window indices) for one area.
# Reads the raw satellite rasters only; writes to ~/nikhil_hp3/maps/<name>/.
#   cd ~/nikhil_hp3 && sbatch code/slurm/workers/prepare_map.sbatch <name> <folder with the satellite .tif files>
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
NAME=${1:?map name, e.g. pokhran}
RAW=${2:?folder with the raw satellite rasters}
OUT=$HP3/maps/$NAME
mkdir -p "$OUT"
echo "rasters found under $RAW:"; find "$RAW" -type f \( -iname '*.tif' -o -iname '*.tiff' -o -iname '*.jp2' \) -exec ls -lh {} \;
T0=$(date +%s)
python scripts/geolocate.py prepare --reference-dir "$RAW" --work-dir "$OUT" --config configs/pipeline_config_v6b.yaml ${BANDS:+--bands $BANDS}
echo "prepare took $(( ($(date +%s) - T0) / 60 )) min"
echo "--- built:"; ls -lh "$OUT"
echo "PREPARE FINISHED"
