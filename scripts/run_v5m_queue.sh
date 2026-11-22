#!/usr/bin/env bash
# v5 steps 7b + 10 GPU queue (docs/V5_EXPERIMENTS.md), one GPU job at a time, resumable:
#   1. waits for the Set B rerun with the rescue after LightGlue (dump/v5/v5b_B.csv) and writes its reports
#   2. smoke test of configs/pipeline_config_v5m.yaml (MIND coarse peaks in the satwarp list), 4 frames < 200 m
#   3. Set A, production cascade (fit-set check: nothing is fitted here)
#   4. Set B, production cascade (confirmation) + reports against v4 and v5b
# Usage: nohup bash scripts/run_v5m_queue.sh > dump/v5/queue_v5m.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=torch
PY=${PY:-/c/ProgramData/anaconda3/envs/hp3_gpu/python.exe}
log() { echo "$(date '+%F %T') $*"; }

log "waiting for dump/v5/v5b_B.csv"
until [ -f dump/v5/v5b_B.csv ]; do sleep 60; done
$PY scripts/compare_runs.py --old dump/v4_B.csv --new dump/v5/v5b_B.csv --labels v4 v5b > dump/v5/compare_B_v4_v5b.md 2>&1
$PY scripts/compare_runs.py --old dump/v5/v5_B.csv --new dump/v5/v5b_B.csv --labels v5 v5b > dump/v5/compare_B_v5_v5b.md 2>&1
$PY scripts/stage_report.py --runs v4=dump/v4_B.csv v5=dump/v5/v5_B.csv v5b=dump/v5/v5b_B.csv > dump/v5/stage_report_B_v5b.md 2>&1
log "v5b Set B reports written (dump/v5/compare_B_v4_v5b.md, compare_B_v5_v5b.md, stage_report_B_v5b.md)"

if [ ! -f dump/v5/smoke_v5m.csv ]; then
  log "v5m smoke test"
  $PY scripts/dev_benchmark.py --config configs/pipeline_config_v5m.yaml --start 1 --every 2 --seed 7 --max-alt 200 \
    --limit 4 --out dump/v5/smoke_v5m.csv > dump/v5/smoke_v5m.log 2>&1
fi
if grep -q "Traceback" dump/v5/smoke_v5m.log || [ ! -f dump/v5/smoke_v5m.csv ]; then
  log "v5m smoke test FAILED (dump/v5/smoke_v5m.log)"; exit 1
fi
log "v5m smoke test ok"

log "Set A, v5m (production cascade)"
bash scripts/run_bench_resume.sh dump/v5/v5m_A.csv dump/v5/v5m_A.log --config configs/pipeline_config_v5m.yaml \
  --start 0 --every 2 --seed 7
log "Set B, v5m (production cascade)"
bash scripts/run_bench_resume.sh dump/v5/v5m_B.csv dump/v5/v5m_B.log --config configs/pipeline_config_v5m.yaml \
  --start 1 --every 2 --seed 7
$PY scripts/compare_runs.py --old dump/v4_B.csv --new dump/v5/v5m_B.csv --labels v4 v5m > dump/v5/compare_B_v4_v5m.md 2>&1
$PY scripts/compare_runs.py --old dump/v5/v5b_B.csv --new dump/v5/v5m_B.csv --labels v5b v5m > dump/v5/compare_B_v5b_v5m.md 2>&1
$PY scripts/stage_report.py --runs v4=dump/v4_B.csv v5b=dump/v5/v5b_B.csv v5m=dump/v5/v5m_B.csv > dump/v5/stage_report_B_v5m.md 2>&1
log "queue done"
