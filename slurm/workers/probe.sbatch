#!/bin/bash
#SBATCH --job-name=hp3_probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# Matcher-variant probe (scripts/matcher_probe_alt.py): every variant at the truth, near it and at decoys.
#   cd ~/nikhil_hp3 && sbatch code/slurm/workers/probe.sbatch <RUN_ID> <MAP> <IMAGES_DIR> <METADATA_CSV> <baseline RUN_ID> [baseline RUN_ID ...] [-- probe options]
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
RUN_ID=${1:?run id}; MAP=${2:?map}; IMAGES=${3:?images dir}; META=${4:?metadata csv}; shift 4
for v in IMAGES META; do case "${!v}" in /*) ;; *) printf -v "$v" '%s' "$HP3/${!v}";; esac; done   # relative to ~/nikhil_hp3
[ -d "$IMAGES" ] || { echo "ERROR: images dir $IMAGES missing"; exit 3; }
[ -f "$META" ] || { echo "ERROR: metadata $META missing"; exit 3; }
CSVS=(); EXTRA=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
  CSVS+=("$HP3/runs/$1/bench.csv"); shift
done
OUT=$HP3/runs/$RUN_ID
[ -f "$OUT/probe.csv" ] && { echo "ERROR: $OUT/probe.csv exists - use a new RUN_ID."; exit 3; }
mkdir -p "$OUT"
python scripts/matcher_probe_alt.py --config configs/pipeline_config_v6b.yaml --reference-dir "$HP3/maps/$MAP" \
    --metadata "$META" --images-dir "$IMAGES" --run "${CSVS[@]}" --out "$OUT/probe.csv" "${EXTRA[@]}" 2>&1 | tee "$OUT/probe.log"
echo "PROBE FINISHED: $OUT"
