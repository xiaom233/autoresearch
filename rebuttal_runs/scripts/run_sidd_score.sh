#!/bin/bash
# Score all extra SIDD baselines into full_eval_1280_extra/<method>_gpu<g>.jsonl.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
RES=rebuttal_runs/E4/sidd/extra_restored
OUT=rebuttal_runs/E4/sidd/full_eval_1280_extra
LOG=rebuttal_runs/E4/sidd/extra_logs
PY=/home/zyli/anaconda3/envs/dfpir/bin/python

score_method() {
  local tag=$1 name=$2
  rm -f "$OUT/${name}"_gpu*.jsonl
  pids=()
  for g in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$g $PY rebuttal_runs/scripts/sidd_extra_score.py \
      --restored-dir "$RES/$tag" \
      --clean-dirs datasets/E4/sidd/test_full datasets/E4/sidd/test_support_scenes \
      --out "$OUT/${name}_gpu${g}.jsonl" --controller "$name" \
      --gpu-id "$g" --num-gpus 8 > "$LOG/score_${name}_gpu${g}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  echo "[$(date +%H:%M)] scored $name: $(cat "$OUT/${name}"_gpu*.jsonl | wc -l) rows"
}

score_method n2n_gauss550 N2N
score_method n2n_gauss25 N2N-gauss25
score_method mambairv2 mambairv2
score_method dip DIP
if [ -d "$RES/n2n_ft" ]; then score_method n2n_ft N2N-ft; fi
if [ -d "$RES/dfpir_ft" ]; then score_method dfpir_ft DFPIR-ft; fi
echo "[$(date +%H:%M)] all scoring done"
