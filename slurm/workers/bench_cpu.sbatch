#!/bin/bash
#SBATCH --job-name=hp3_bench_cpu
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# CPU-only variant for a quick end-to-end check when no GPU is free (slower: fewer candidates fit in
# the 25 s budget, so scores are NOT comparable with GPU runs). Same arguments as bench.sbatch.
# Runs the pipeline on a set of frames with a simulated 5 km prior (seeded), saves one trace JSON per
# frame, then writes the deep analysis (scripts/analyze_run.py). Outputs: ~/nikhil_hp3/runs/<RUN_ID>/
#
#   cd ~/nikhil_hp3 && sbatch code/slurm/workers/bench.sbatch <RUN_ID> <MAP> <IMAGES_DIR> <METADATA_CSV> [dev_benchmark options]
#
# Common options: --limit 5 (smoke test) | --start 0 --every 2 (Set A) | --start 1 --every 2 (Set B)
#                 --seed 7 (default here) | --set key=value (config override) | --gt-lat-col / --gt-lon-col
# Env: CONFIG=configs/pipeline_config_v6b.yaml (default).
# A RUN_ID that already has bench.csv is refused (never overwrite a finished run): pick a new one.
# A RUN_ID with only a .partial.jsonl (job hit the time limit) is resumed automatically.
source "$HOME/nikhil_hp3/code/slurm/workers/bench_body.sh"
