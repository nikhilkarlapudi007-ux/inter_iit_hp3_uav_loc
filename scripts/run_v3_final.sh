#!/usr/bin/env bash
# Held-out evaluation of the v3 cascade: full 500 dev frames, 4 x 125 chunks, seeds 23-26
# (the same frames, offsets and chunking as scripts/run_hybrid_final.sh, so dump/final_hybrid_c*.csv
# and dump/v3_final_c*.csv compare image by image).  Nothing is tuned on these runs.
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=torch
CFG=${CFG:-configs/pipeline_config_v3.yaml}
OUT=${OUT:-v3_final}        # output prefix: dump/${OUT}_c{0..3}.csv
for i in 0 1 2 3; do
  bash scripts/run_bench_resume.sh dump/${OUT}_c$i.csv dump/${OUT}_c$i.log \
    --config "$CFG" --start $((i*125)) --limit 125 --seed $((23+i)) --resume
done
echo "$OUT done"
