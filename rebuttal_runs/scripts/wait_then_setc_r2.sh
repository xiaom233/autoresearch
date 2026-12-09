#!/bin/bash
# Wait for the two setC R2 decisions, copy the R1 strategy to R2, then train.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
LOG=rebuttal_runs/DS1017_ROBUSTNESS/setc_r2_watcher.log
TASKS=rebuttal_runs/DS1017_ROBUSTNESS/tasks_r2_setC.psv
PIDFILE=rebuttal_runs/DS1017_ROBUSTNESS/setc_r2_watcher.pid
NAMES="blind_0001_setC blind_0003_setC"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo running; exit 0; fi
echo $$ > "$PIDFILE"
log() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
log "setC R2 watcher start"

for _ in $(seq 1 180); do
  missing=0
  for n in $NAMES; do
    [ -f "rebuttal_runs/E6B_full24/challenges/$n/predicted_params_R2.json" ] || missing=$((missing+1))
  done
  [ "$missing" -eq 0 ] && break
  log "waiting for $missing R2 decisions"
  sleep 60
done

for n in $NAMES; do
  d=rebuttal_runs/E6B_full24/challenges/$n
  if [ -f "$d/predicted_params_R2.json" ] && [ ! -f "$d/training_strategy_R2.json" ]; then
    cp "$d/training_strategy_R1.json" "$d/training_strategy_R2.json"
  fi
done
{
  for n in $NAMES; do
    echo "bash rebuttal_runs/scripts/e6b_full24_train_reflect.sh $n R2|${n}_R2"
  done
} > "$TASKS"
log "starting setC R2 queue"
bash scripts/exp_launcher.sh start "$TASKS" 0,1,2,3,4,5,6,7 >> "$LOG" 2>&1
log "setC R2 queue started; watcher exit"
rm -f "$PIDFILE"
