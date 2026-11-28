# Shared body of bench.sbatch (GPU) and bench_cpu.sbatch (CPU check); sourced with the job's arguments.
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
RUN_ID=${1:?run id}; MAP=${2:?map name under ~/nikhil_hp3/maps}; IMAGES=${3:?images dir}; META=${4:?metadata csv}
shift 4
CONFIG=${CONFIG:-configs/pipeline_config_v6b.yaml}
OUT=$HP3/runs/$RUN_ID
REF=$HP3/maps/$MAP
[ -f "$OUT/bench.csv" ] && { echo "ERROR: $OUT/bench.csv exists - finished runs are never overwritten. Use a new RUN_ID."; exit 3; }
[ -f "$REF/mosaic_1m.tif" ] || { echo "ERROR: $REF/mosaic_1m.tif missing - run prepare_map.sbatch $MAP first."; exit 3; }
mkdir -p "$OUT"
RESUME=""; [ -f "$OUT/bench.partial.jsonl" ] && RESUME="--resume" && echo "resuming from $OUT/bench.partial.jsonl"
HAS_SEED=0; for a in "$@"; do [ "$a" = "--seed" ] && HAS_SEED=1; done
SEED_ARG=""; [ $HAS_SEED = 0 ] && SEED_ARG="--seed 7"
# Our HPC runs keep the 30 s plan (comparable with every earlier run), although the branch default is now
# "no time limit" (29 Nov). TIME_LIMIT=0 in the job's environment runs without it.
TL_ARG=""; HAS_TL=0; for a in "$@"; do [ "$a" = "--time-limit" ] && HAS_TL=1; done
[ "${TIME_LIMIT:-1}" = 1 ] && [ $HAS_TL = 0 ] && TL_ARG="--time-limit"
{ echo "run_id: $RUN_ID"; echo "job: $SLURM_JOB_ID on $(hostname), $(date)"; echo "commit: $(cat COMMIT 2>/dev/null)";
  echo "config: $CONFIG"; echo "map: $REF"; echo "images: $IMAGES"; echo "metadata: $META"; echo "args: $SEED_ARG $TL_ARG $* $RESUME"; echo "time limit: $([ -n "$TL_ARG" ] || [ $HAS_TL = 1 ] && echo on || echo OFF)";
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "no GPU (CPU run)"; } > "$OUT/run_info.txt"
cp "$CONFIG" "$OUT/config_used.yaml"

python scripts/dev_benchmark.py --config "$CONFIG" --reference-dir "$REF" --images-dir "$IMAGES" --metadata "$META" \
    --trace-dir "$OUT/trace" --out "$OUT/bench.csv" $SEED_ARG $TL_ARG "$@" $RESUME 2>&1 | tee -a "$OUT/bench.log"

echo "=== analysis ==="
GT_ARGS=$(echo " $* " | grep -oE -- '--gt-(lat|lon)-col [^ ]+' | tr '\n' ' ' || true)
# the analysis never fails the job: the benchmark CSV is the result, the analysis can be re-run (analyze.sbatch)
( python scripts/analyze_run.py --run "$OUT/bench.csv" --metadata "$META" --images-dir "$IMAGES" \
    --mosaic "$REF/mosaic_1m.tif" --trace-dir "$OUT/trace" $GT_ARGS --out "$OUT/analysis" 2>&1 | tee -a "$OUT/bench.log" ) \
  || echo "WARNING: analysis failed (benchmark results are complete in $OUT/bench.csv)"
echo "BENCH FINISHED: $OUT"
