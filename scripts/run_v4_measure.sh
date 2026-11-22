#!/usr/bin/env bash
# v4 re-measurement (resumable): Set B (odd rows, offset seed 7) with the v4 draft config, then the
# held-out 500 frames (4 x 125, seeds 23-26) -- the same frames, offsets and chunking as dump/v3_B.csv
# and dump/v3_final_c*.csv.  Nothing is tuned on these runs.  Per-frame checkpoints (.partial.jsonl);
# re-running this script continues where it stopped.
set -u
cd "$(dirname "$0")/.."
CFG=${CFG:-configs/pipeline_config_v4.yaml}
echo "$(date '+%F %T') v4 measurement: Set B"
bash scripts/run_bench_resume.sh dump/v4_B.csv dump/v4_B.log --config "$CFG" --start 1 --every 2 --seed 7 --resume
echo "$(date '+%F %T') v4 measurement: held-out 500"
CFG="$CFG" OUT=v4_final bash scripts/run_v3_final.sh
echo "$(date '+%F %T') v4 measurement done"
