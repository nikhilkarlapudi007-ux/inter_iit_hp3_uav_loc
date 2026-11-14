#!/usr/bin/env bash
# DEV: Set A gate fit per mode, then full-500 runs (seeds 23-26, 4x125) for swin_lg and dense_lg.
# Each step resumes from its per-row checkpoint after a crash (max 5 attempts).
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE GEOLOC_FFT_BACKEND=scipy PYTHONIOENCODING=utf-8
PY=${PY:-/c/ProgramData/anaconda3/envs/hp3_gpu/python.exe}
bench() {  # out log args...
  local out=$1 log=$2; shift 2
  [ -f "$out" ] && { echo "skip $out (exists)"; return 0; }
  for a in 1 2 3 4 5; do
    echo "$(date '+%F %T') start $out attempt $a"
    $PY scripts/dev_benchmark.py "$@" --out "$out" $([ $a -gt 1 ] && echo --resume) >> "$log" 2>&1
    [ -f "$out" ] && { echo "$(date '+%F %T') done $out"; return 0; }
    echo "$(date '+%F %T') crashed (see $log), resuming"
  done
  echo "GAVE UP on $out"; return 1
}
for mode in swin_lg dense_lg; do
  bench dump/bench_calib_A_$mode.csv dump/bench_calib_A_$mode.log --mode $mode --start 0 --every 2 --seed 7
  [ -f weights/confidence_model_$mode.json ] || $PY scripts/calibrate_confidence.py --bench dump/bench_calib_A_$mode.csv       --out weights/confidence_model_$mode.json > dump/calib_$mode.log 2>&1
done
for mode in swin_lg dense_lg; do
  for i in 0 1 2 3; do
    bench dump/bench_full_${mode}_$i.csv dump/bench_full_${mode}_$i.log --mode $mode \
        --start $((i*125)) --limit 125 --seed $((23+i))
  done
done
echo "$(date '+%F %T') ALL DONE"
