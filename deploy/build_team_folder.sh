#!/bin/bash
# Builds the submission team folder (team_kit/interface/SPEC.md) for one pipeline config, from this repository:
#   team/  Dockerfile requirements.txt gpu_check.py          (team image, FROM the published base)
#          code/run code/preprocess                          (serve / preprocessing entry points)
#          code/app/{src,third_party/lightglue,scripts,runtime_config.py,config.yaml}
#          models/<every weights/ file the config names> + models/torch_cache (SuperPoint / LightGlue)
#   bash deploy/build_team_folder.sh <pipeline config> <out dir>
# The container forces the 30 s plan on (deploy/runtime_config.py). Caches (__pycache__, .DS_Store) are left out.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CFG=${1:?pipeline config, e.g. configs/pipeline_config_v7_3.yaml}
OUT=${2:?output team folder}
[ -f "$ROOT/$CFG" ] || { echo "missing $CFG"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists: pick a new folder (never overwrite a team folder)"; exit 1; }
mkdir -p "$OUT/code/app/scripts" "$OUT/code/app/third_party" "$OUT/models"
cp "$ROOT/deploy/Dockerfile" "$ROOT/deploy/requirements.txt" "$ROOT/deploy/gpu_check.py" "$OUT/"
[ -f "$ROOT/deploy/.dockerignore" ] && cp "$ROOT/deploy/.dockerignore" "$OUT/"
cp "$ROOT/deploy/run" "$ROOT/deploy/preprocess" "$OUT/code/"; chmod +x "$OUT/code/run" "$OUT/code/preprocess"
cp "$ROOT/deploy/runtime_config.py" "$OUT/code/app/"
cp "$ROOT/$CFG" "$OUT/code/app/config.yaml"
rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude .DS_Store "$ROOT/src" "$OUT/code/app/"
rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude .DS_Store --exclude .git "$ROOT/third_party/lightglue" "$OUT/code/app/third_party/"
for f in __init__.py geolocate.py build_reference.py config_paths.py; do cp "$ROOT/scripts/$f" "$OUT/code/app/scripts/"; done
# models: every weights/<file> the config names ({coarse} templates expanded to dense / swin), the Swin safetensors
# fallback, and the torch hub cache with the SuperPoint / LightGlue checkpoints
python3 - "$ROOT" "$CFG" "$OUT/models" <<'EOF'
import re, shutil, sys
from pathlib import Path
root, cfg, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
names = set(re.findall(r"weights/([A-Za-z0-9_.{}\-]+)", (root / cfg).read_text()))
files = set()
for n in names:
    for c in ([n.replace("{coarse}", k) for k in ("dense", "swin")] if "{coarse}" in n else [n]):
        p = root / "weights" / c
        if p.exists():
            files.add(p)
        elif p.suffix == ".pth" and p.with_suffix(".safetensors").exists():
            files.add(p.with_suffix(".safetensors"))
        else:
            print(f"  (not in weights/, skipped: {c})")
for p in sorted(files):
    shutil.copy2(p, out / p.name); print("  model:", p.name)
EOF
cp -R "$ROOT/weights/torch_cache" "$OUT/models/"
find "$OUT" \( -name __pycache__ -o -name .DS_Store \) -prune -exec rm -rf {} +
echo "team folder: $OUT ($(du -sh "$OUT" | cut -f1)); config: $CFG"
