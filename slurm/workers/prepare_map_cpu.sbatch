#!/bin/bash
#SBATCH --job-name=hp3_prep_cpu
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# CPU part of the map build (no GPU needed): 1 m + 0.5 m mosaics, overviews, CFOG caches 2/4/8/16 m.
# Also runs the unit tests once (CPU) as an environment check. The GPU part (window indices) is
# prepare_map.sbatch afterwards; it skips everything already built here.
#   cd ~/nikhil_hp3 && sbatch code/slurm/workers/prepare_map_cpu.sbatch <name> <folder with the satellite .tif files> [bands, e.g. 1,2,3,4]
#   Bands go as the 3rd argument (or BANDS with '+' between them): sbatch --export splits on commas, so
#   --export=ALL,BANDS=1,2,3 passes only band 1 (round 5 bug: the 'RGB' Dahisar maps were band 1).
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
NAME=${1:?map name, e.g. pokhran}
RAW=${2:?folder with the raw satellite rasters}
OUT=$HP3/maps/$NAME
BANDS=${3:-${BANDS:-}}; BANDS=${BANDS//+/,}
echo "bands requested: ${BANDS:-default (mean of 1-3)}"
mkdir -p "$OUT"
python -c "import torch, cv2, rasterio, timm, kornia; print('imports OK: torch', torch.__version__, 'opencv', cv2.__version__, 'rasterio', rasterio.__version__)"
echo "--- unit tests (CPU) ---"
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests 2>&1 | tail -3 || true
echo "rasters under $RAW:"; find "$RAW" -type f -iname '*.tif' -exec ls -lh {} \;
T0=$(date +%s)
python scripts/geolocate.py prepare --reference-dir "$RAW" --work-dir "$OUT" --config configs/pipeline_config_v6b.yaml ${BANDS:+--bands $BANDS} --no-index
echo "CPU prepare took $(( ($(date +%s) - T0) / 60 )) min"
ls -lh "$OUT"
echo "PREPARE_CPU FINISHED"
