#!/bin/bash
# After the non-LLM training/eval finishes (orchestrator2), rerun all AutoIR
# evaluations on the canonical fixed LQ (the first pass crashed after one row
# per GPU) and produce the aggregate.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
REQ=rebuttal_runs/ICML_SERVER_REQUESTS
TASKS=$REQ/nonllm_seta/tasks.psv
LOG=$REQ/logs/orchestrator3.log
PID=$REQ/logs/orchestrator3.pid
if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo running; exit 0; fi
echo $$ > "$PID"
log() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
log "orchestrator3 start"
while true; do
  pending=$(wc -l < "$TASKS" 2>/dev/null || echo 0)
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  if [ "$pending" -eq 0 ] && [ "$busy" -eq 0 ]; then break; fi
  sleep 120
done
log "non-LLM queue and GPU idle"

run_eval() {
  local mode=$1 sel=$2 out=$3 extra=${4:-}
  for g in 0 1 2 3 4 5 6 7; do
    nohup .venv/bin/python3 rebuttal_runs/scripts/eval_icml_fixed_lq.py $mode \
      --selection $sel $extra --out $REQ/eval/${out}_gpu$g.jsonl \
      --gpu-id $g --num-gpus 8 > $REQ/logs/eval_${out}_gpu$g.log 2>&1 &
  done
  wait
  log "$out eval done"
}

run_eval autoir $REQ/eval/selection_robustness_all.jsonl robustness
run_eval autoir $REQ/eval/selection_D_predicted.jsonl D_predicted
run_eval autoir $REQ/gt_chain/selection_gt_chain.jsonl gt_chain
if [ -s "$REQ/nonllm_seta/selection_nonllm.jsonl" ]; then
  run_eval autoir $REQ/nonllm_seta/selection_nonllm.jsonl nonllm
fi

.venv/bin/python3 rebuttal_runs/scripts/aggregate_icml_requests.py > $REQ/logs/aggregate.log 2>&1
log "aggregate done"
log "orchestrator3 exit"
rm -f "$PID"
