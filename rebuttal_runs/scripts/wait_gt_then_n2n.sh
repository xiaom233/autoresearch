#!/bin/bash
# Wait for the GT-chain queue and GPU work to finish, then start N2N-ft.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
GT_TASKS=rebuttal_runs/ICML_SERVER_REQUESTS/gt_chain/tasks.psv
N2N_TASKS=rebuttal_runs/ICML_SERVER_REQUESTS/n2n_ft/tasks.psv
LOG=rebuttal_runs/ICML_SERVER_REQUESTS/logs/wait_gt_n2n.log
PID=rebuttal_runs/ICML_SERVER_REQUESTS/logs/wait_gt_n2n.pid
if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo running; exit 0; fi
echo $$ > "$PID"
log() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
log "watcher start"
while true; do
  pending=$(wc -l < "$GT_TASKS" 2>/dev/null || echo 0)
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  if [ "$pending" -eq 0 ] && [ "$busy" -eq 0 ]; then break; fi
  log "gt_pending=$pending gpu_procs=$busy"
  sleep 120
done
log "GT queue drained; starting N2N queue"
bash scripts/exp_launcher.sh start "$N2N_TASKS" 0,1,2,3,4,5,6,7 >> "$LOG" 2>&1
log "N2N queue started; watcher exit"
rm -f "$PID"
