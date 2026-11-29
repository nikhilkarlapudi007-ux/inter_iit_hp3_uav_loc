#!/bin/bash
# Resubmits every benchmark run whose job died before writing bench.csv (e.g. killed by the node, exit 0:9) and that
# is not queued or running now. Each run resumes from its bench.partial.jsonl with its original config and arguments
# (read from run_info.txt). Then rebuilds the comparison tables given as "name spec..." lines in an optional file.
#   bash ~/nikhil_hp3/code/slurm/resume_killed.sh <run-id prefix, e.g. r9_1129_0026>     (DRY=1 in front: only list)
set -euo pipefail
cd "$(readlink -f "$HOME/nikhil_hp3")"      # the real path: the login node can show a stale listing of the home path
P=${1:?run-id prefix, e.g. r9_1129_0026}
W=code/slurm/workers
busy=$( (sacct -X -n -P -S now-7days --format=JobID,State,SubmitLine%1000 | awk -F'|' '$2=="RUNNING" || $2=="PENDING" || $2=="REQUEUED"' \
        | grep -oE "bench.sbatch [^ ]+" | awk '{print $2}' | tr '\n' ' ') || true)
n=0; jobs=""
for d in runs/${P}_*; do
  [ -d "$d" ] || continue
  id=$(basename "$d")
  [ -f "$d/bench.csv" ] && continue
  [ -f "$d/run_info.txt" ] || continue
  case " $busy " in *" $id "*) echo "$id: still queued / running"; continue;; esac
  cfg=$(sed -n 's/^config: //p' "$d/run_info.txt"); map=$(basename "$(sed -n 's/^map: //p' "$d/run_info.txt")")
  img=$(sed -n 's/^images: //p' "$d/run_info.txt"); meta=$(sed -n 's/^metadata: //p' "$d/run_info.txt")
  args=$(sed -n 's/^args: //p' "$d/run_info.txt" | sed -e 's/--resume//g' -e 's/--time-limit//g' -e 's/--seed 7//g')
  tl=$(grep -q '^time limit: OFF' "$d/run_info.txt" && echo 0 || echo 1)
  if [ "${DRY:-0}" = 1 ]; then echo "$id: WOULD resubmit (dry run; args: $args)"; continue; fi
  j=$(sbatch --parsable --export=ALL,CONFIG=$cfg,TIME_LIMIT=$tl $W/bench.sbatch "$id" "$map" "$img" "$meta" $args)
  echo "$id: resubmitted as job $j (resumes; args: $args)"; jobs="$jobs:$j"; n=$((n+1))
done
echo "$n run(s) resubmitted${jobs:+, jobs ${jobs#:}}"
