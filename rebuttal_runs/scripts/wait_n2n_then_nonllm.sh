#!/bin/bash
# After the N2N-ft queue drains: evaluate N2N-ft, then run the deterministic
# non-LLM controller training queue and evaluate it.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
REQ=rebuttal_runs/ICML_SERVER_REQUESTS
N2N_TASKS=$REQ/n2n_ft/tasks.psv
NONLLM_TASKS=$REQ/nonllm_seta/tasks.psv
LOG=$REQ/logs/orchestrator2.log
PID=$REQ/logs/orchestrator2.pid
if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo running; exit 0; fi
echo $$ > "$PID"
log() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
log "orchestrator2 start"

# Wait for N2N queue drain.
while true; do
  pending=$(wc -l < "$N2N_TASKS" 2>/dev/null || echo 0)
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  if [ "$pending" -eq 0 ] && [ "$busy" -eq 0 ]; then break; fi
  sleep 120
done
log "N2N queue drained"

for g in 0 1 2 3 4 5 6 7; do
  nohup .venv/bin/python3 rebuttal_runs/scripts/eval_icml_fixed_lq.py n2n \
    --ckpt-dir $REQ/n2n_ft/ckpts --out $REQ/eval/n2n_ft_gpu$g.jsonl \
    --gpu-id $g --num-gpus 8 > $REQ/logs/eval_n2n_ft_gpu$g.log 2>&1 &
done
wait
log "N2N-ft eval done"

# Non-LLM tasks (decisions may finish while earlier stages run).
while [ ! -s "$REQ/nonllm_seta/nonllm_summary.json" ]; do
  log "waiting for non-LLM controller summary"
  sleep 120
done
.venv/bin/python3 rebuttal_runs/scripts/build_icml_nonllm_tasks.py >> "$LOG" 2>&1
log "starting non-LLM queue"
bash scripts/exp_launcher.sh start "$NONLLM_TASKS" 0,1,2,3,4,5,6,7 >> "$LOG" 2>&1

while true; do
  pending=$(wc -l < "$NONLLM_TASKS" 2>/dev/null || echo 0)
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  if [ "$pending" -eq 0 ] && [ "$busy" -eq 0 ]; then break; fi
  sleep 120
done
log "non-LLM queue drained"
.venv/bin/python3 rebuttal_runs/scripts/collect_icml_nonllm.py >> "$LOG" 2>&1
if [ -s "$REQ/nonllm_seta/selection_nonllm.jsonl" ]; then
  for g in 0 1 2 3 4 5 6 7; do
    nohup .venv/bin/python3 rebuttal_runs/scripts/eval_icml_fixed_lq.py autoir \
      --selection $REQ/nonllm_seta/selection_nonllm.jsonl \
      --out $REQ/eval/nonllm_gpu$g.jsonl --gpu-id $g --num-gpus 8 \
      > $REQ/logs/eval_nonllm_gpu$g.log 2>&1 &
  done
  wait
  log "non-LLM eval done"
fi
log "orchestrator2 exit"
rm -f "$PID"
