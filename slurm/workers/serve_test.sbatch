#!/bin/bash
#SBATCH --job-name=hp3_serve
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# End-to-end container test without Docker: builds the team folder for CONFIG (deploy/build_team_folder.sh), then runs
# its code/run serve through the serve protocol (scripts/serve_test.py) on a map built under ~/nikhil_hp3/maps, with the
# priors of an earlier benchmark run, and scores with the kit's score.py.
#   cd ~/nikhil_hp3 && sbatch --export=ALL,CONFIG=configs/pipeline_config_v7_3.yaml code/slurm/workers/serve_test.sbatch \
#        <RUN_ID> <MAP> <IMAGES_DIR> <METADATA_CSV> <PRIORS bench.csv> [--limit N]
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
RUN_ID=${1:?run id}; MAP=${2:?map}; IMAGES=${3:?images}; META=${4:?metadata}; PRI=${5:?priors bench.csv}; shift 5
CONFIG=${CONFIG:?CONFIG=configs/... required}
case "$PRI" in /*) ;; *) PRI=$HP3/$PRI;; esac        # relative to ~/nikhil_hp3 (the job runs in code/)
[ -f "$PRI" ] || { echo "ERROR: priors file $PRI missing"; exit 3; }
OUT=$HP3/runs/$RUN_ID
[ -f "$OUT/serve/results.csv" ] && { echo "ERROR: $OUT finished already - use a new RUN_ID"; exit 3; }
mkdir -p "$OUT"
# resume after a kill: the team folder and the answered frames (serve/results.partial.csv) are kept
[ -d "$OUT/team" ] || bash deploy/build_team_folder.sh "$CONFIG" "$OUT/team"
python scripts/serve_test.py --team "$OUT/team" --preprocess "$HP3/maps/$MAP" --images "$IMAGES" --metadata "$META" \
    --priors-from "$PRI" --out "$OUT/serve" "$@" 2>&1 | tee -a "$OUT/serve_test.log"
echo "SERVE TEST FINISHED: $OUT"
