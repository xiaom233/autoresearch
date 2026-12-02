#!/bin/bash
# Quick SIDD extra baselines: N2N gauss5-50, N2N gauss25 (sensitivity), MambaIRv2.
# GPUs 1-7 (GPU0 reserved for DIP calibration). Each shard processes test_full
# then test_support_scenes; scoring is a separate step.
set -uo pipefail
ROOT=/data/zyli/projects/autoresearch
cd "$ROOT" || exit 1
SIDD=datasets/E4/sidd
RES=rebuttal_runs/E4/sidd/extra_restored
LOG=rebuttal_runs/E4/sidd/extra_logs
NGPU=7
PY_DFPIR=/home/zyli/anaconda3/envs/dfpir/bin/python
PY_MAMBA=/home/zyli/anaconda3/envs/mambair/bin/python

run_method() {
  local tag=$1 env_py=$2 method=$3 ckpt=$4
  pids=()
  for s in $(seq 0 $((NGPU-1))); do
    gpu=$((s+1))
    (
      for split in test_full test_support_scenes; do
        CUDA_VISIBLE_DEVICES=$gpu $env_py rebuttal_runs/scripts/sidd_extra_restore.py \
          --method "$method" --pairs-dir "$SIDD/$split" \
          --out-dir "$RES/$tag" --gpu-id 0 --shard-id "$s" --num-gpus "$NGPU" \
          ${ckpt:+--checkpoint "$ckpt"} \
          > "$LOG/${tag}_${split}_shard${s}.log" 2>&1
      done
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  echo "[$(date +%H:%M)] $tag done"
}

run_method n2n_gauss550 "$PY_DFPIR" n2n benchmark/Neighbor2Neighbor/pretrained_model/model_gauss5-50_b4e100r02.pth
run_method n2n_gauss25 "$PY_DFPIR" n2n benchmark/Neighbor2Neighbor/pretrained_model/model_gauss25_b4e100r02.pth
run_method mambairv2 "$PY_MAMBA" mambair ""

echo "[$(date +%H:%M)] quick SIDD baselines finished"
