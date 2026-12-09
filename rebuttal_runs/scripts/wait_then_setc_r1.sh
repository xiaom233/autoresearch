#!/bin/bash
# Wait for the current rep3 R1 trainings (and all GPU work) to finish and for
# the setC R1 decisions, then launch the setC R1 training queue.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
TASKS=rebuttal_runs/DS1017_ROBUSTNESS/tasks_r1_setC.psv
LOG=rebuttal_runs/DS1017_ROBUSTNESS/setc_r1_watcher.log
PIDFILE=rebuttal_runs/DS1017_ROBUSTNESS/setc_r1_watcher.pid

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "watcher already running"; exit 0
fi
echo $$ > "$PIDFILE"
log() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
log "setC R1 watcher start"

gpu_busy() {
  local n
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  echo "$n"
}
train_running() {
  pgrep -f "python3 train.py" | while read -r pid; do
    tr '\0' '\n' < /proc/$pid/cmdline 2>/dev/null | head -1
  done | grep -c "python3" || true
}

deadline=$(( $(date +%s) + 6*3600 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  busy=$(gpu_busy)
  missing=0
  while IFS='|' read -r _cmd tag; do
    name="${tag%_R1}"
    d=rebuttal_runs/E6B_full24/challenges/${name}
    [ -f "$d/predicted_params_R1.json" ] || missing=$((missing+1))
  done < "$TASKS"
  if [ "$busy" -eq 0 ] && [ "$missing" -eq 0 ]; then
    break
  fi
  log "gpu_procs=$busy missing_r1_decisions=$missing"
  sleep 120
done
log "starting setC R1 queue"
bash scripts/exp_launcher.sh start "$TASKS" 0,1,2,3,4,5,6,7 >> "$LOG" 2>&1
log "setC R1 queue started; watcher exit"
rm -f "$PIDFILE"
