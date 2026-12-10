#!/bin/bash
# After the GT-chain queue drains: collect GT selections, evaluate (canonical
# fixed LQ) the robustness six runs + GT-chain + D + N2N zero-shot, then start
# the N2N-ft training queue.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
REQ=rebuttal_runs/ICML_SERVER_REQUESTS
GT_TASKS=$REQ/gt_chain/tasks.psv
N2N_TASKS=$REQ/n2n_ft/tasks.psv
LOG=$REQ/logs/orchestrator.log
PID=$REQ/logs/orchestrator.pid
if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo running; exit 0; fi
echo $$ > "$PID"
log() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
log "orchestrator start"

while true; do
  pending=$(wc -l < "$GT_TASKS" 2>/dev/null || echo 0)
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  if [ "$pending" -eq 0 ] && [ "$busy" -eq 0 ]; then break; fi
  sleep 120
done
log "GT queue drained"

.venv/bin/python3 rebuttal_runs/scripts/collect_icml_gt_chain.py > $REQ/logs/collect_gt.log 2>&1
.venv/bin/python3 rebuttal_runs/scripts/build_icml_eval_selections.py >> $REQ/logs/collect_gt.log 2>&1
log "selections built"

# AutoIR evals on 8 GPUs: robustness six runs, then GT-chain+D.
for g in 0 1 2 3 4 5 6 7; do
  nohup .venv/bin/python3 rebuttal_runs/scripts/eval_icml_fixed_lq.py autoir \
    --selection $REQ/eval/selection_robustness_all.jsonl \
    --out $REQ/eval/robustness_gpu$g.jsonl --gpu-id $g --num-gpus 8 \
    > $REQ/logs/eval_robustness_gpu$g.log 2>&1 &
done
wait
log "robustness six-run eval done"

for g in 0 1 2 3 4 5 6 7; do
  nohup .venv/bin/python3 rebuttal_runs/scripts/eval_icml_fixed_lq.py autoir \
    --selection $REQ/eval/selection_D_predicted.jsonl \
    --out $REQ/eval/D_predicted_gpu$g.jsonl --gpu-id $g --num-gpus 8 \
    > $REQ/logs/eval_D_gpu$g.log 2>&1 &
done
wait
log "D eval done"

if [ -s $REQ/gt_chain/selection_gt_chain.jsonl ]; then
  for g in 0 1 2 3 4 5 6 7; do
    nohup .venv/bin/python3 rebuttal_runs/scripts/eval_icml_fixed_lq.py autoir \
      --selection $REQ/gt_chain/selection_gt_chain.jsonl \
      --out $REQ/eval/gt_chain_gpu$g.jsonl --gpu-id $g --num-gpus 8 \
      > $REQ/logs/eval_gt_gpu$g.log 2>&1 &
  done
  wait
  log "GT-chain eval done"
fi

for g in 0 1 2 3 4 5 6 7; do
  nohup .venv/bin/python3 rebuttal_runs/scripts/eval_icml_fixed_lq.py n2n \
    --zero-shot --out $REQ/eval/n2n_zero_shot_gpu$g.jsonl \
    --gpu-id $g --num-gpus 8 \
    > $REQ/logs/eval_n2n_zero_gpu$g.log 2>&1 &
done
wait
log "N2N zero-shot eval done"

log "starting N2N-ft queue"
bash scripts/exp_launcher.sh start "$N2N_TASKS" 0,1,2,3,4,5,6,7 >> "$LOG" 2>&1
log "N2N queue started; orchestrator exit"
rm -f "$PID"
