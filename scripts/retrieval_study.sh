#!/usr/bin/env bash
# Coarse-retrieval study (resumable): every step skips work whose output already exists, so
# re-running this script after an interruption continues where it stopped.
#   1. record the full coarse output (300 peaks, Swin sims, 1 m re-scores) for Set A and Set B
#   2. build DINOv2-S and ConvNeXt-T window indexes next to the Swin index
#   3. score the recorded peaks with both indexes
#   4. offline benchmark (recall@K by ordering, logistic re-ranker fit on A, evaluated on B)
#   5. dense-search variants on the low-altitude frames (1 m resolution; yaw +-2 / +-4 deg in 2 deg steps, +-4 in 4 deg steps, +-6 in 3 deg steps; altitude scale +-5 %)
# It does NOT integrate anything into the pipeline or re-run the pipeline benchmarks.
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=${GEOLOC_FFT_BACKEND:-torch}
PY=${PY:-/c/ProgramData/anaconda3/envs/hp3_gpu/python.exe}
log() { echo "$(date '+%F %T') $*"; }

# 1. recordings (record_coarse.py appends per frame and skips frames already in --out)
for s in "A 0" "B 1"; do set -- $s
  if [ "$(wc -l < dump/coarse_$1.jsonl 2>/dev/null || echo 0)" -lt 250 ]; then
    log "recording Set $1"; $PY scripts/record_coarse.py --start $2 --every 2 --seed 7 --local-top 150 --out dump/coarse_$1.jsonl >> dump/coarse_$1.log 2>&1
  fi
done

# 2. window indexes (build_swin_index skips sides whose .npz exists)
[ -f dataset/reference/mosaic_1m_dinov2_590.npz ] || { log "dinov2 index"; $PY scripts/build_desc_index.py --tag dinov2 --model vit_small_patch14_dinov2 --weights weights/dinov2_vits14.pth >> dump/index_dinov2.log 2>&1; }
[ -f dataset/reference/mosaic_1m_convnext_590.npz ] || { log "convnext index"; $PY scripts/build_desc_index.py --tag convnext --model convnext_tiny --weights weights/convnext_tiny_timm.pth >> dump/index_convnext.log 2>&1; }

# 3. score the recorded peaks with each index (fast; chained A -> A.dinov2 -> A.dinov2.convnext)
for s in A B; do
  [ -f dump/coarse_$s.dinov2.jsonl ] || $PY scripts/score_peaks_with_index.py --records dump/coarse_$s.jsonl --tag dinov2 --model vit_small_patch14_dinov2 --weights weights/dinov2_vits14.pth --out dump/coarse_$s.dinov2.jsonl >> dump/score_peaks.log 2>&1
  [ -f dump/coarse_$s.full.jsonl ] || $PY scripts/score_peaks_with_index.py --records dump/coarse_$s.dinov2.jsonl --tag convnext --model convnext_tiny --weights weights/convnext_tiny_timm.pth --out dump/coarse_$s.full.jsonl >> dump/score_peaks.log 2>&1
done

# 4. offline benchmark
log "benchmark"; $PY scripts/retrieval_bench.py --fit dump/coarse_A.full.jsonl --eval dump/coarse_B.full.jsonl --max-alt 200 > dump/retrieval_bench_low.txt 2>&1
$PY scripts/retrieval_bench.py --fit dump/coarse_A.full.jsonl --eval dump/coarse_B.full.jsonl --min-alt 200 > dump/retrieval_bench_high.txt 2>&1

# 5. dense-search variants, low-altitude frames of Set B only (evaluation needs no fitting; the 1 m
#    variant costs ~33 s per frame).  Same offsets as the baseline recording of Set B.  Each variant
#    list is then scored with the DINOv2 index so that the cheap re-ranker can be evaluated on it
#    (scripts/retrieval_bench.py --fit dump/coarse_A.full.jsonl --eval dump/coarse_B_<v>.dinov2.jsonl --max-alt 200).
for v in yaw 1m yaw4 scale yaw4s yaw6; do
  n=0; [ -f dump/coarse_B_$v.jsonl ] && n=$(wc -l < dump/coarse_B_$v.jsonl)
  if [ "$n" -lt 160 ]; then     # 161 Set B frames below 200 m
    log "variant $v Set B"; $PY scripts/record_coarse.py --config configs/dev_coarse_$v.yaml --start 1 --every 2 --seed 7 --max-alt 200 --local-top 0 --swin-k 0 --out dump/coarse_B_$v.jsonl >> dump/coarse_B_$v.log 2>&1
  fi
  [ -f dump/coarse_B_$v.dinov2.jsonl ] || $PY scripts/score_peaks_with_index.py --records dump/coarse_B_$v.jsonl --tag dinov2 --model vit_small_patch14_dinov2 --weights weights/dinov2_vits14.pth --out dump/coarse_B_$v.dinov2.jsonl >> dump/score_peaks.log 2>&1
done
$PY scripts/compare_variants.py --base dump/coarse_B.jsonl --variants dump/coarse_B_yaw.jsonl dump/coarse_B_1m.jsonl dump/coarse_B_yaw4.jsonl dump/coarse_B_scale.jsonl dump/coarse_B_yaw4s.jsonl dump/coarse_B_yaw6.jsonl > dump/variants_B.txt 2>&1
log "retrieval study done"
