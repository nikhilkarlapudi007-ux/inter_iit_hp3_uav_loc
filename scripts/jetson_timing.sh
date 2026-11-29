#!/bin/bash
# Jetson timing run (docs/JETSON_TIMING.md): our current model, NO time limit, on a spread of Pokhran frames.
# Records the power mode, logs memory / power with tegrastats, and prints a summary: time per frame by altitude band,
# frames over 30 s, peak RAM. Send back the whole output folder.
#   bash scripts/jetson_timing.sh <pokhran map folder> <pokhran images folder> [every=10] [config]
#   e.g. bash scripts/jetson_timing.sh /media/usb/pokhran_map /media/usb/pokhran/images
#   TIME_LIMIT=1 bash scripts/jetson_timing.sh ...   -> with the 30 s plan on (what the submission does)
set -uo pipefail
MAP=${1:?map folder (mosaic_1m.tif, mosaic_0.5m.tif, caches, indices)}
IMG=${2:?images folder (png + metadata.csv)}
EVERY=${3:-10}
CFG=${4:-configs/pipeline_config_v7_6.yaml}
cd "$(dirname "$0")/.."
TL=""; [ "${TIME_LIMIT:-0}" = 1 ] && TL="--time-limit"
OUT=jetson_timing_$(date +%m%d_%H%M)${TL:+_limit}; mkdir -p "$OUT"
{ echo "date: $(date)"; echo "commit: $(git rev-parse --short HEAD 2>/dev/null)"; echo "config: $CFG"; echo "every: $EVERY"; echo "time limit: ${TL:-off}"
  echo "--- power mode"; nvpmodel -q 2>&1 || sudo -n nvpmodel -q 2>&1 || echo "(nvpmodel not available)"
  echo "--- device"; cat /proc/device-tree/model 2>/dev/null; echo; free -m; } > "$OUT/run_info.txt"
[ -f weights/swin_tiny_patch4_window7_224.safetensors ] || [ -f weights/swin_tiny_patch4_window7_224.pth ] || \
  { echo "missing weights/swin_tiny_patch4_window7_224.safetensors (not in git: copy it from Nikhil)"; exit 1; }
TPID=""
if command -v tegrastats >/dev/null; then tegrastats --interval 1000 --logfile "$OUT/tegrastats.log" & TPID=$!; fi
python3 scripts/dev_benchmark.py --config "$CFG" --reference-dir "$MAP" --images-dir "$IMG" --metadata "$IMG/metadata.csv" \
    --start 0 --every "$EVERY" $TL --out "$OUT/nolimit.csv" 2>&1 | tee "$OUT/nolimit.log"
[ -n "$TPID" ] && kill "$TPID" 2>/dev/null
python3 - "$OUT" <<'EOF' | tee "$OUT/summary.txt"
import csv, re, sys, statistics as st
out = sys.argv[1]
rows = list(csv.DictReader(open(f"{out}/nolimit.csv")))
t = [(float(r["alt"]), float(r["time"]), r["status"]) for r in rows]
print(f"frames: {len(t)}   first frame (includes warm-up): {t[0][1]:.1f} s" if t else "no frames")
ts = [x[1] for x in t[1:]] or [x[1] for x in t]
q = sorted(ts)
print(f"time per frame (without the first): mean {st.mean(ts):.1f} s, median {st.median(ts):.1f} s, "
      f"p95 {q[int(0.95 * (len(q) - 1))]:.1f} s, max {max(ts):.1f} s")
print(f"frames over 30 s: {sum(x > 30 for x in ts)} of {len(ts)};  over 25 s: {sum(x > 25 for x in ts)}")
for lo, hi in ((0, 300), (300, 1000), (1000, 2000), (2000, 9999)):
    b = [x[1] for x in t[1:] if lo <= x[0] < hi]
    if b:
        print(f"  {lo}-{hi} m: n={len(b):2d}  mean {st.mean(b):5.1f} s  max {max(b):5.1f} s  over 30 s: {sum(x > 30 for x in b)}")
try:
    ram = [int(m.group(1)) for m in re.finditer(r"RAM (\d+)/\d+MB", open(f"{out}/tegrastats.log").read())]
    tot = re.search(r"RAM \d+/(\d+)MB", open(f"{out}/tegrastats.log").read()).group(1)
    print(f"RAM used (whole device, incl. GPU): idle-ish {ram[0]} MB, peak {max(ram)} MB of {tot} MB")
except Exception as e:
    print(f"(no tegrastats memory: {e})")
EOF
echo "done: send the folder $OUT"
