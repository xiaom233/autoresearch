#!/bin/bash
# Evaluate P2 selections (A, B, C, E, D_new) with the hybrid fixed-LQ + VGG-LPIPS pass.
# Run on the six working GPUs 0-5 after P2 training finishes. F metrics are
# reused from ds1017_lpips/E6B_final (same pass, setA subset).
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
PY=/home/zyli/anaconda3/envs/dfpir/bin/python
P2=rebuttal_runs/DS1017_REPAIR/P2_ablation
SEL=$P2/selection
OUT=$P2/metrics
LOG=$P2/logs
NGPU=8

mkdir -p "$OUT/A" "$OUT/B" "$OUT/C" "$OUT/E" "$OUT/D_new" "$LOG"
# idempotent: clear previous evaluation outputs (regenerable)
rm -f "$OUT/A"/*.jsonl "$OUT/B"/*.jsonl "$OUT/C"/*.jsonl "$OUT/E"/*.jsonl "$OUT/D_new"/*.jsonl
# D_new selection = the three retrained non-default scenarios.
.venv/bin/python3 - <<'EOF'
import json
P2='rebuttal_runs/DS1017_REPAIR/P2_ablation'
rows=[json.loads(l) for l in open(f'{P2}/selection/selection_D_dc.jsonl')]
new={'blind_0012','blind_0018','blind_0020'}
with open(f'{P2}/selection/selection_D_new.jsonl','w') as f:
    for r in rows:
        if r['scenario_id'] in new:
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
EOF
for pair in "A selection_A_random.jsonl" "B selection_B_qwen.jsonl" "C selection_C_dc_star.jsonl" "E selection_E_dc_rs.jsonl" "D_new selection_D_new.jsonl"; do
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
