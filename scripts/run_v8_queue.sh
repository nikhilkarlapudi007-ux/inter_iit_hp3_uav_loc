#!/usr/bin/env bash
# v8 A/B queue (docs/V8_EXPERIMENTS.md): Set A then Set B with configs/pipeline_config_v8.yaml.  Pausable and resumable.
#
#   bash scripts/v8_ctl.sh start     # launch detached (survives the terminal / agent session)
#   bash scripts/v8_ctl.sh pause     # stop after killing the running frame (at most one frame is lost)
#   bash scripts/v8_ctl.sh resume    # continue from the per-frame checkpoints
#   bash scripts/v8_ctl.sh status    # progress
#
# How it resumes: every frame is checkpointed to <out>.partial.jsonl by dev_benchmark.py, and this queue ALWAYS passes
# --resume (scripts/run_bench_resume.sh does not on its first attempt, which would delete the checkpoint after a
# pause).  Finished sets (the CSV exists) are skipped.  The prior offsets are drawn for every row in order, so a
# resumed run uses exactly the same offsets.  A crash (GPU driver reset) restarts the set after 30 s; the file
# dump/v8/PAUSE stops the loop instead.
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=${GEOLOC_FFT_BACKEND:-torch}
PY=${PY:-/c/ProgramData/anaconda3/envs/hp3_gpu/python.exe}
CFG=${CFG:-configs/pipeline_config_v8.yaml}
D=dump/v8
mkdir -p "$D"
QLOG="$D/queue.log"
echo $$ > "$D/queue.pid"

run_set() {   # name start
  local name=$1 start=$2 out="$D/v8_$1.csv" log="$D/v8_$1.log"
  [ -f "$out" ] && { echo "$(date '+%F %T') skip $out (exists)" >> "$QLOG"; return 0; }
  for a in $(seq 1 30); do
    [ -f "$D/PAUSE" ] && { echo "$(date '+%F %T') paused before $out" >> "$QLOG"; return 1; }
    echo "$(date '+%F %T') start $out attempt $a" >> "$QLOG"
    "$PY" scripts/dev_benchmark.py --config "$CFG" --start "$start" --every 2 --seed 7 --out "$out" --resume >> "$log" 2>&1
    [ -f "$out" ] && { echo "$(date '+%F %T') done $out" >> "$QLOG"; return 0; }
    [ -f "$D/PAUSE" ] && { echo "$(date '+%F %T') paused during $out" >> "$QLOG"; return 1; }
    echo "$(date '+%F %T') crashed (see $log), resuming in 30 s" >> "$QLOG"; sleep 30
  done
  echo "$(date '+%F %T') GAVE UP on $out" >> "$QLOG"; return 1
}

run_set A 0 && run_set B 1 && echo "$(date '+%F %T') queue finished" >> "$QLOG"
rm -f "$D/queue.pid"
