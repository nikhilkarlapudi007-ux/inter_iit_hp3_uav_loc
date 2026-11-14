#!/usr/bin/env bash
# DEV: run dev_benchmark.py with automatic resume after a crash (max 30 attempts, 30 s apart).
#   scripts/run_bench_resume.sh OUT.csv LOG [dev_benchmark args...]
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=${GEOLOC_FFT_BACKEND:-torch}
PY=${PY:-/c/ProgramData/anaconda3/envs/hp3_gpu/python.exe}
out=$1 log=$2; shift 2
[ -f "$out" ] && { echo "skip $out (exists)"; exit 0; }
for a in $(seq 1 30); do
  echo "$(date '+%F %T') start $out attempt $a"
  $PY scripts/dev_benchmark.py "$@" --out "$out" $([ $a -gt 1 ] && echo --resume) >> "$log" 2>&1
  [ -f "$out" ] && { echo "$(date '+%F %T') done $out"; exit 0; }
  echo "$(date "+%F %T") crashed (see $log), resuming in 30 s"; sleep 30
done
echo "GAVE UP on $out"; exit 1
