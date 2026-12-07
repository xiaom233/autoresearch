#!/bin/bash
# Evaluate the plain-Swin P2 cells A0/B0/C0/D0 (hybrid fixed-LQ + VGG-LPIPS).
# Set P2_PY to use the locked python3.10 env that reproduces the canonical LQ.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
PY=${P2_PY:-$ROOT/.venv/bin/python3}
P2=rebuttal_runs/DS1017_REPAIR/P2_ablation
SEL=$P2/selection
OUT=$P2/metrics
LOG=$P2/logs
NGPU=8

mkdir -p "$OUT/A0" "$OUT/B0" "$OUT/C0" "$OUT/D0" "$LOG"
rm -f "$OUT/A0"/*.jsonl "$OUT/B0"/*.jsonl "$OUT/C0"/*.jsonl "$OUT/D0"/*.jsonl
for pair in "A0 selection_A0_random_swin.jsonl" "B0 selection_B0_qwen_swin.jsonl" \
            "C0 selection_C0_dc_star_swin.jsonl" "D0 selection_D0_swin.jsonl"; do
  set -- $pair; name=$1; sel=$2
  pids=()
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g $PY rebuttal_runs/scripts/eval_full24_hybrid.py \
      --selection "$SEL/$sel" --out "$OUT/$name/${name}_gpu${g}.jsonl" \
      --gpu-id 0 --shard-id "$g" --num-gpus $NGPU --lpips \
      > "$LOG/eval_${name}_gpu${g}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  echo "$name rows: $(cat $OUT/$name/*.jsonl | wc -l)"
done
