#!/bin/bash
#SBATCH --job-name=hp3_analyze
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# Re-run only the analysis of finished run(s) (CPU). Several CSVs = analysed together (e.g. Set A + B).
#   cd ~/nikhil_hp3 && sbatch code/slurm/workers/analyze.sbatch <OUT_NAME> <MAP> <IMAGES_DIR> <METADATA_CSV> <RUN_ID> [RUN_ID ...]
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
NAME=${1:?output name}; MAP=${2:?map}; IMAGES=${3:?images dir}; META=${4:?metadata csv}; shift 4
CSVS=(); TRS=()
for r in "$@"; do CSVS+=("$HP3/runs/$r/bench.csv"); TRS+=("$HP3/runs/$r/trace"); done
python scripts/analyze_run.py --run "${CSVS[@]}" --metadata "$META" --images-dir "$IMAGES" \
    --mosaic "$HP3/maps/$MAP/mosaic_1m.tif" --trace-dir "${TRS[@]}" ${GT_ARGS:-} --out "$HP3/runs/analysis_$NAME"
echo "ANALYZE FINISHED: $HP3/runs/analysis_$NAME"
