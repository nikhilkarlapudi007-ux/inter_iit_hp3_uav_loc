#!/usr/bin/env bash
# Final evaluation of the hybrid cascade (online mode): full 500, 4 x 125 chunks, seeds 23-26.
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=torch
for i in 0 1 2 3; do
  bash scripts/run_bench_resume.sh dump/final_hybrid_c$i.csv dump/final_hybrid_c$i.log \
    --mode hybrid --start $((i*125)) --limit 125 --seed $((23+i)) --resume
done
echo "final hybrid done"
