#!/bin/bash
#SBATCH --job-name=hp3_noans
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# Gallery of the frames with no answer: UAV frame next to the top candidates (CPU).
#   cd ~/nikhil_hp3 && sbatch code/slurm/workers/no_answer_gallery.sbatch <OUT_NAME> <MAP> <IMAGES_DIR> <METADATA_CSV> <RUN_ID> [RUN_ID ...]
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
NAME=${1:?output name}; MAP=${2:?map}; IMAGES=${3:?images dir}; META=${4:?metadata csv}; shift 4
CSVS=()
for r in "$@"; do CSVS+=("$HP3/runs/$r/bench.csv"); done
python scripts/no_answer_gallery.py --run "${CSVS[@]}" --metadata "$META" --images-dir "$IMAGES" \
    --mosaic "$HP3/maps/$MAP/mosaic_1m.tif" --top-k ${TOP_K:-8} --out "$HP3/runs/$NAME"
