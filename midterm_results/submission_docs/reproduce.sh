#!/usr/bin/env bash
# Team IIT_6621: reproduces evidence/results.csv, score.json, runtime_profile.csv, summary.json
# (and timing.csv) from our FROZEN submission on the full development set (500 images).
#
#   KIT=<team kit root> TEAM=<team folder that holds frozen/> DEV=<dev set: images/ + metadata.csv> \
#       bash evidence/reproduce.sh
#
# HARDWARE (see design note section 5). No Jetson Orin NX was available. The frozen arm64 image
# only runs under QEMU CPU emulation on our x86 laptop, where every image exceeds 30 s. The submitted
# evidence was therefore produced by evidence/native_harness.py:
#   - the frozen files (frozen/solution.tar: code/ models/ preprocess/), verified against the freeze
#     value with the kit's tools/freeze.py (verify + extract), run natively on the laptop GPU;
#   - the kit's own harness code (harness/evaluate.py: serve protocol, 30 s / 60 s rules, restarts,
#     output writers; validate_output.py; score.py) for everything else; only `docker run` is
#     replaced by `python <frozen>/code/run serve`.
#   Laptop: AMD Ryzen 5 5600H (6C/12T), NVIDIA RTX 3050 Laptop GPU 4 GB, 7.3 GB RAM, Windows 11,
#   Python 3.11.18, torch 2.6.0+cu124, numpy 2.2.6, opencv 4.14, rasterio 1.4.4, kornia 0.9.0, timm 1.0.31.
#
# On the target (Jetson Orin NX 16 GB, 15 W, nvpmodel -m 2) use the organisers' harness directly:
#   python3 $KIT/harness/evaluate.py --submission $TEAM --freeze-value $FREEZE_VALUE \
#       --map <map> --dataset $DEV --shuffle 0
#
# Software added to the base image uav-geoloc-base:jp6-arm64 (container/Dockerfile, requirements.txt):
#   torch 2.8.0, torchvision 0.23.0 (Jetson cu126 wheels), numpy 1.26.4,
#   opencv-contrib-python-headless 4.10.0.84, scipy 1.13.1, rasterio 1.4.4, pyproj 3.7.1,
#   affine 2.4.0, pandas 2.2.3, PyYAML 6.0.2, packaging 24.2, kornia 0.8.1, timm 1.0.15
#
# Seeds: the solution resets numpy / OpenCV / torch RNGs to 7 before every image (answers do not
# depend on image order); image order fixed by --shuffle 0.
set -euo pipefail

KIT=${KIT:-team_kit}
TEAM=${TEAM:-submission}
DEV=${DEV:-dev_set}
FREEZE_VALUE=${FREEZE_VALUE:-6f62de7df8314f39b1a52ef7e467833e049df7ea56bf95092366d855d07eb6dd}
OUT=${OUT:-runs/iit_6621_midterm_native}
HERE=$(cd "$(dirname "$0")" && pwd)

# 1. the frozen files must match the freeze value
python3 "$KIT/tools/freeze.py" "$TEAM" --check "$FREEZE_VALUE"

# 2. run the frozen solution over the whole development set with the kit's harness logic
#    (native_harness.py reads the kit from $KIT)
KIT="$KIT" python3 "$HERE/native_harness.py" --submission "$TEAM" --freeze-value "$FREEZE_VALUE" \
    --dataset "$DEV" --out "$OUT" --shuffle 0

# 3. evidence/ holds these files unchanged
ls -l "$OUT"/results.csv "$OUT"/score.json "$OUT"/runtime_profile.csv "$OUT"/summary.json "$OUT"/timing.csv
