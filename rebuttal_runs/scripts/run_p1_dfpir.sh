#!/bin/bash
# P1: official DFPIR 5D + official CLIP task prompts on the 24 synthetic
# scenarios, same hybrid fixed-LQ test as DS-1017. 8 scenario shards.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
PY=/home/zyli/anaconda3/envs/dfpir/bin/python
P1=rebuttal_runs/DS1017_REPAIR/P1_DFPIR_official
mkdir -p "$P1/metrics" "$P1/logs"
# idempotent: clear previous shard outputs (regenerable)
rm -f "$P1"/metrics/dfpir_shard*.jsonl
pids=()
for s in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$s $PY rebuttal_runs/scripts/eval_dfpir_official_synthetic.py \
    --protocol "$P1/protocol.json" --out "$P1/metrics/dfpir_shard${s}.jsonl" \
    --gpu-id 0 --shard-id "$s" --num-shards 8 --tile 1024 \
    > "$P1/logs/shard${s}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
rows=$(cat "$P1"/metrics/dfpir_shard*.jsonl 2>/dev/null | wc -l)
echo "P1 DFPIR rows: $rows"
if [ "$rows" -ne 8400 ]; then echo "P1 expected 8400 rows, got $rows"; exit 1; fi
