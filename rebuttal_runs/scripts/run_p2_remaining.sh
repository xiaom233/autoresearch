#!/bin/bash
# Wait for the first P2 wave (6 tasks on GPU0-5) to finish, then run the
# remaining 21 tasks on the same six GPUs. GPU6/7 are in an NVML error state
# and were excluded after draining/failing tasks on 2026-12-03.
set -u
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
P2=rebuttal_runs/DS1017_REPAIR/P2_ablation

# PIDs of the first-wave gpu_runner workers (GPU0-5).
FIRST_WAVE="2398243 2398244 2398245 2398246 2398247 2398248"
while ps -p $(echo $FIRST_WAVE | tr ' ' ',') > /dev/null 2>&1; do
  sleep 60
done
# Safety: no train.py should remain before the next wave.
while pgrep -f '[.]venv/bin/python3 train[.]py' > /dev/null 2>&1; do
  sleep 30
done
echo "[$(date +%H:%M)] first wave finished; starting remaining 21 tasks on GPU0-5" \
  >> "$P2/logs/remaining_watcher.log"
for g in 0 1 2 3 4 5; do
  nohup bash scripts/gpu_runner.sh "$g" "$P2/remaining_tasks.psv" \
    > "$P2/logs/gpu${g}_runner_remaining.log" 2>&1 &
done
echo "[$(date +%H:%M)] remaining queue launched" >> "$P2/logs/remaining_watcher.log"
