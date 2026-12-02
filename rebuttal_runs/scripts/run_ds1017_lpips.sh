#!/bin/bash
# Re-evaluate DS-1017 selections with VGG-LPIPS on the hybrid fixed-LQ protocol.
# 24 shards (3 workers per GPU); each shard processes the four selection sets.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
PY=/home/zyli/anaconda3/envs/dfpir/bin/python
OUT=rebuttal_runs/ds1017_lpips
LOG=rebuttal_runs/ds1017_lpips/logs
mkdir -p "$OUT" "$LOG"

declare -A SETS=(
  [E6A_R0]=rebuttal_runs/E6A_full24/selection.jsonl
  [E6A_final]=rebuttal_runs/E6A_full24/selection_final.jsonl
  [E6B_final]=rebuttal_runs/E6B_full24/selection_final.jsonl
  [E6C_final]=rebuttal_runs/E6C_support_size/selection_final.jsonl
)
NSHARD=24

pids=()
for s in $(seq 0 $((NSHARD-1))); do
  gpu=$((s % 8))
  (
    for name in E6A_R0 E6A_final E6B_final E6C_final; do
      CUDA_VISIBLE_DEVICES=$gpu $PY rebuttal_runs/scripts/eval_full24_hybrid.py \
        --selection "${SETS[$name]}" \
        --out "$OUT/$name/${name}_shard${s}.jsonl" \
        --gpu-id 0 --shard-id "$s" --num-gpus "$NSHARD" --lpips \
        > "$LOG/${name}_shard${s}.log" 2>&1
    done
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "[$(date +%H:%M)] DS-1017 LPIPS eval done"
