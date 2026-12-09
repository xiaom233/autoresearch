#!/bin/bash
# Wait for the Exp2 27-training queue to finish, then start the DS-1017
# robustness R0 queue (E6-A rep3 + E6-B setC). Auto-advance, no GPU overlap.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
EXP2_TASKS=rebuttal_runs/DC_CLR_RS_VIS/exp2/tasks.psv
ROB_TASKS=rebuttal_runs/DS1017_ROBUSTNESS/tasks_r0.psv
LOG=rebuttal_runs/DS1017_ROBUSTNESS/watcher.log
PIDFILE=rebuttal_runs/DS1017_ROBUSTNESS/watcher.pid
mkdir -p rebuttal_runs/DS1017_ROBUSTNESS

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "watcher already running pid $(cat "$PIDFILE")"
  exit 0
fi
echo $$ > "$PIDFILE"

log() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
log "watcher start"

exp2_running() {
  local n=0
  for pid in $(pgrep -f "train.py" 2>/dev/null); do
    if tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -q "AR_CKPT_PREFIX=.*DC_CLR_RS_VIS/exp2"; then
      n=$((n+1))
    fi
  done
  echo "$n"
}

while true; do
  pending=$(wc -l < "$EXP2_TASKS" 2>/dev/null || echo 0)
  running=$(exp2_running)
  if [ "$pending" -eq 0 ] && [ "$running" -eq 0 ]; then
    break
  fi
  sleep 60
done
log "exp2 queue drained (pending=0, running=0)"

# Give blind-ID agents time to produce predictions/strategies before occupying GPUs.
deadline=$(( $(date +%s) + 4*3600 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  missing=0
  for i in $(seq -w 1 24); do
    d=rebuttal_runs/E6A_full24/challenges/blind_00${i}_rep3
    [ -f "$d/predicted_params.json" ] || missing=$((missing+1))
    d=rebuttal_runs/E6B_full24/challenges/blind_00${i}_setC
    [ -f "$d/predicted_params.json" ] || missing=$((missing+1))
    [ -f "$d/training_strategy.json" ] || missing=$((missing+1))
  done
  gpu_procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  if [ "$gpu_procs" -gt 0 ]; then
    log "waiting for $gpu_procs GPU compute process(es) before starting the queue"
    sleep 120
    continue
  fi
  [ "$missing" -eq 0 ] && break
  log "waiting for agent outputs: $missing missing"
  sleep 120
done
log "starting robustness R0 queue (GPUs idle)"
bash scripts/exp_launcher.sh start "$ROB_TASKS" 0,1,2,3,4,5,6,7 >> "$LOG" 2>&1
log "robustness R0 queue started; watcher exit"
rm -f "$PIDFILE"
