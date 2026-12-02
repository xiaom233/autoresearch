#!/bin/bash
# DIP full SIDD inference: 7 shards on GPUs 0-6, fixed steps from calibration.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
SIDD=datasets/E4/sidd
RES=rebuttal_runs/E4/sidd/extra_restored/dip
LOG=rebuttal_runs/E4/sidd/extra_logs
CALIB=rebuttal_runs/E4/sidd/extra_calib/dip_steps.json
PY=/home/zyli/anaconda3/envs/doubledip/bin/python
NGPU=7

pids=()
for s in $(seq 0 $((NGPU-1))); do
  (
    for split in test_full test_support_scenes; do
      CUDA_VISIBLE_DEVICES=$s $PY rebuttal_runs/scripts/sidd_extra_restore.py \
        --method dip --pairs-dir "$SIDD/$split" --out-dir "$RES" \
        --calib-file "$CALIB" --gpu-id 0 --shard-id "$s" --num-gpus "$NGPU" \
        > "$LOG/dip_${split}_shard${s}.log" 2>&1
    done
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "[$(date +%H:%M)] DIP done"
