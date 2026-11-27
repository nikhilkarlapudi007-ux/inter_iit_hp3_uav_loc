#!/bin/bash
# Safe on the login node: only ls / find / head / du. No Python, no jobs.
# Prints what is inside the datasets + cluster info, into one text file.

mkdir -p ~/nikhil_hp3/runs; OUT=~/nikhil_hp3/runs/inspect_report.txt
exec > >(tee "$OUT") 2>&1

echo "===== where is provided_datasets ====="
for d in /provided_datasets ~/provided_datasets /scratch/provided_datasets /scratch/$USER/provided_datasets; do
  [ -d "$d" ] && echo "FOUND: $d" && DS="$d"
done
[ -z "$DS" ] && DS=$(find / -maxdepth 3 -type d -name provided_datasets 2>/dev/null | head -1) && echo "FOUND by search: $DS"
[ -z "$DS" ] && { echo "provided_datasets NOT FOUND"; exit 1; }

for name in pokhran dahiser; do
  P="$DS/$name"
  echo; echo "################ $name  ($P) ################"
  echo "--- total size"; du -sh "$P" 2>/dev/null
  echo "--- folders (3 levels)"; find "$P" -maxdepth 3 -type d | head -60
  echo "--- file types (count by extension)"
  find "$P" -type f | sed -E 's/.*\.([^./]+)$/\1/' | sort | uniq -c | sort -rn | head -20
  echo "--- big files (> 50 MB)"; find "$P" -type f -size +50M -exec ls -lh {} \; | awk '{print $5, $9}' | head -40
  echo "--- every CSV: path, rows, header + 3 lines"
  find "$P" -type f -iname "*.csv" | head -20 | while read c; do
    echo ">> $c   ($(wc -l < "$c") lines)"; head -4 "$c"; echo
  done
  echo "--- other text/json/yaml/md files"; find "$P" -type f \( -iname "*.json" -o -iname "*.txt" -o -iname "*.md" -o -iname "*.yaml" \) | head -20
  echo "--- 5 sample image names"; find "$P" -type f \( -iname "*.png" -o -iname "*.tif*" -o -iname "*.jpg" \) | head -5
done

echo; echo "===== scratch space ====="
ls -ld /scratch/$USER 2>&1; df -h /scratch ~ 2>/dev/null
echo; echo "===== what is already in home ====="; ls -la ~ | head -40
echo; echo "===== GPU partition ====="; sinfo -p gpu 2>&1; scontrol show node gpu01 2>/dev/null | grep -E "Gres|RealMemory|CPUTot"
echo; echo "===== modules ====="; module avail 2>&1 | grep -iE "anaconda|cuda|gdal" | head
echo; echo "Saved to $OUT"
