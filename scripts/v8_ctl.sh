#!/usr/bin/env bash
# Control the v8 A/B queue (scripts/run_v8_queue.sh): start | pause | resume | status.  Windows / Git Bash.
set -u
cd "$(dirname "$0")/.."
D=dump/v8
mkdir -p "$D"

running() {   # the dev_benchmark processes of this queue (PowerShell: Git Bash cannot see their command lines)
  powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" |
    Where-Object { \$_.CommandLine -like '*dev_benchmark.py*pipeline_config_v8*' } | ForEach-Object { \$_.ProcessId }"
}

launch() {
  local others
  others=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" |
    Where-Object { \$_.CommandLine -notlike '*pipeline_config_v8*' } | Measure-Object).Count" | tr -d '\r')
  [ "${others:-0}" != "0" ] && { echo "another python.exe is running (one GPU job at a time); not starting"; exit 1; }
  [ -n "$(running | tr -d '\r\n ')" ] && { echo "already running"; exit 0; }
  rm -f "$D/PAUSE"
  # detached: survives the terminal / agent session that started it
  # (one argument without spaces: Start-Process joins -ArgumentList unquoted; the script cd's to the repo itself)
  powershell -NoProfile -Command "Start-Process -WindowStyle Hidden -FilePath 'C:\Program Files\Git\bin\bash.exe' \
    -ArgumentList '/d/projects/InterIIT-15-Ideaforge/scripts/run_v8_queue.sh'"
  echo "started (log: $D/queue.log, $D/v8_A.log, $D/v8_B.log)"
}

case "${1:-status}" in
  start|resume) launch ;;
  pause)
    touch "$D/PAUSE"
    for p in $(running | tr -d '\r'); do
      powershell -NoProfile -Command "Stop-Process -Id $p -Force" && echo "stopped dev_benchmark pid $p"
    done
    echo "paused: the queue loop exits instead of restarting; 'resume' continues from the checkpoints" ;;
  status)
    for s in A B; do
      if [ -f "$D/v8_$s.csv" ]; then echo "Set $s: done ($D/v8_$s.csv)"
      elif [ -f "$D/v8_$s.partial.jsonl" ]; then echo "Set $s: $(wc -l < "$D/v8_$s.partial.jsonl") / 250 frames checkpointed"
      else echo "Set $s: not started"; fi
    done
    [ -f "$D/PAUSE" ] && echo "PAUSE file present"
    echo "running dev_benchmark pids: $(running | tr -d '\r' | tr '\n' ' ')"
    tail -3 "$D/queue.log" 2>/dev/null ;;
  *) echo "usage: $0 start|pause|resume|status"; exit 2 ;;
esac
