#!/bin/bash
# DS-1017 post-processing orchestrator: P2 collect/eval/aggregate -> P3 trace -> P1 DFPIR.
# Safe to invoke repeatedly: flock prevents concurrent runs, DONE markers prevent redo.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
P2=rebuttal_runs/DS1017_REPAIR/P2_ablation
P3=rebuttal_runs/DS1017_REPAIR/P3_rounds
P1=rebuttal_runs/DS1017_REPAIR/P1_DFPIR_official
LOG=rebuttal_runs/DS1017_REPAIR/postprocess.log
LOCK=/tmp/ds1017_postprocess.lock

exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[$(date +%H:%M)] orchestrator already running; exit" | tee -a "$LOG"
  exit 0
fi

if [ -s "$P2/tasks_resume_all.psv" ] || pgrep -f '[.]venv/bin/python3 train[.]py' >/dev/null 2>&1; then
  echo "[$(date +%H:%M)] P2 training still running; exit" | tee -a "$LOG"
  exit 0
fi

echo "[$(date +%H:%M)] postprocess start" >> "$LOG"
if [ ! -f "$P2/DONE_POSTPROCESS" ]; then
  echo "[$(date +%H:%M)] P2 collect" >> "$LOG"
  .venv/bin/python3 rebuttal_runs/scripts/p2_collect.py >> "$LOG" 2>&1 || { echo "P2 collect FAILED" >> "$LOG"; exit 1; }
  echo "[$(date +%H:%M)] P2 eval" >> "$LOG"
  bash rebuttal_runs/scripts/p2_eval.sh >> "$LOG" 2>&1 || { echo "P2 eval FAILED" >> "$LOG"; exit 1; }
  echo "[$(date +%H:%M)] P2 aggregate" >> "$LOG"
  .venv/bin/python3 rebuttal_runs/scripts/p2_aggregate.py >> "$LOG" 2>&1 || { echo "P2 aggregate FAILED" >> "$LOG"; exit 1; }
  touch "$P2/DONE_POSTPROCESS"
  echo "[$(date +%H:%M)] P2 DONE_POSTPROCESS" >> "$LOG"
fi

if [ ! -f "$P3/DONE" ]; then
  echo "[$(date +%H:%M)] P3 trace" >> "$LOG"
  .venv/bin/python3 rebuttal_runs/scripts/build_p3_rounds.py >> "$LOG" 2>&1 || { echo "P3 FAILED" >> "$LOG"; exit 1; }
  touch "$P3/DONE"
  echo "[$(date +%H:%M)] P3 DONE" >> "$LOG"
fi

if [ ! -f "$P1/DONE" ]; then
  echo "[$(date +%H:%M)] P1 DFPIR official eval" >> "$LOG"
  bash rebuttal_runs/scripts/run_p1_dfpir.sh >> "$LOG" 2>&1 || { echo "P1 FAILED" >> "$LOG"; exit 1; }
  touch "$P1/DONE"
  echo "[$(date +%H:%M)] P1 DONE" >> "$LOG"
fi

echo "[$(date +%H:%M)] postprocess complete" >> "$LOG"
