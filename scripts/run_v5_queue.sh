#!/usr/bin/env bash
# v5 GPU queue (docs/V5_EXPERIMENTS.md), resumable: every step skips what is already done.
#   1. waits for the Set A record-all run (dump/v5/v5_A.csv, started separately with run_bench_resume.sh)
#   2. refits the LightGlue gate on Set A (scripts/fit_gates_v5.py --write) and points the v5 config at it
#   3. Set B with configs/pipeline_config_v5.yaml (frozen gates, production cascade) + reports vs v4
#   4. MIND coarse records on Set A and Set B below 200 m (scripts/record_coarse.py) + comparison vs CFOG
# Usage: nohup bash scripts/run_v5_queue.sh > dump/v5/queue.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=torch
PY=${PY:-/c/ProgramData/anaconda3/envs/hp3_gpu/python.exe}
log() { echo "$(date '+%F %T') $*"; }

log "waiting for dump/v5/v5_A.csv"
until [ -f dump/v5/v5_A.csv ]; do sleep 60; done
log "Set A done"

if [ ! -f weights/confidence_model_dense_lg_v5.json ]; then
  $PY scripts/fit_gates_v5.py --bench dump/v5/v5_A.csv --write > dump/v5/fit_gates_A.txt 2>&1 || { log "gate refit FAILED (dump/v5/fit_gates_A.txt)"; exit 1; }
  log "LightGlue gate refitted: weights/confidence_model_dense_lg_v5.json (dump/v5/fit_gates_A.txt)"
fi
sed -i 's#confidence_model: "weights/confidence_model_{coarse}_lg_v3.json"   \# = ..._lg.json + feature ranges#confidence_model: "weights/confidence_model_{coarse}_lg_v5.json"   \# v5: refitted on Set A (scripts/fit_gates_v5.py)#' configs/pipeline_config_v5.yaml
grep -q "_lg_v5.json" configs/pipeline_config_v5.yaml || { log "could not point the v5 config at the v5 gate"; exit 1; }

log "Set B (v5, frozen gates)"
bash scripts/run_bench_resume.sh dump/v5/v5_B.csv dump/v5/v5_B.log --config configs/pipeline_config_v5.yaml \
  --start 1 --every 2 --seed 7
$PY scripts/stage_report.py --runs v4=dump/v4_B.csv v5=dump/v5/v5_B.csv > dump/v5/stage_report_B.md 2>&1
$PY scripts/compare_runs.py --old dump/v4_B.csv --new dump/v5/v5_B.csv --labels v4 v5 > dump/v5/compare_B_v4_v5.md 2>&1
$PY scripts/fit_gates_v5.py --bench dump/v5/v5_B.csv --eval > dump/v5/fit_gates_B_eval.txt 2>&1
log "Set B reports written (dump/v5/stage_report_B.md, compare_B_v4_v5.md)"

if [ ! -f dataset/reference_v3/mosaic_1m_mind_2m_6.json ]; then
  log "waiting for the MIND cache build"
  until [ -f dataset/reference_v3/mosaic_1m_mind_2m_6.json ]; do sleep 30; done
fi
for S in A B; do
  st=$([ $S = A ] && echo 0 || echo 1)
  log "MIND coarse records, Set $S below 200 m"
  $PY scripts/record_coarse.py --config configs/dev_coarse_mind.yaml --start $st --every 2 --seed 7 --max-alt 200 \
    --local-top 0 --swin-k 0 --out dump/v5/coarse_${S}_mind.jsonl --crops dump/v5/crops_mind >> dump/v5/coarse_mind.log 2>&1
done
$PY scripts/compare_coarse_desc.py --a cfog=dump/coarse_A.full.jsonl,dump/coarse_B.full.jsonl \
  --b mind=dump/v5/coarse_A_mind.jsonl,dump/v5/coarse_B_mind.jsonl > dump/v5/coarse_cfog_vs_mind.md 2>&1
log "queue done"
