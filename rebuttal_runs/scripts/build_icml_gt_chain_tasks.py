#!/usr/bin/env python3
"""Build the 24 GT-chain training tasks (Swin+SG, setA supports)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS/gt_chain"
SCEN = [f"blind_{i:04d}" for i in range(1, 25)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for d in (OUT / "logs", OUT / "experiments"):
        d.mkdir(exist_ok=True)
    tasks = []
    for sid in SCEN:
        gt = ROOT / f"exp41/degradation_gt/{sid}_params.json"
        d = json.load(open(gt))
        assert d.get("pipeline"), sid
        ch = ROOT / f"rebuttal_runs/E6B_full24/challenges/{sid}_setA"
        assert ch.is_dir(), ch
        ck = OUT / "experiments" / sid
        log = OUT / "logs" / f"{sid}.log"
        cmd = (
            "CUDA_VISIBLE_DEVICES=GPU_ID "
            f"AR_PARAMS_PATH={gt.relative_to(ROOT)} "
            f"AR_VAL_PARAMS_PATH={gt.relative_to(ROOT)} "
            f"AR_CHALLENGE_DIR={ch.relative_to(ROOT)} "
            "AR_EPOCH_BUDGET=2 AR_LEARNING_RATE=0.0005 AR_BATCH_SIZE=16 AR_LOSS_FN=l1 "
            "AR_SEED=42 AR_SKIP_FINAL_VAL=1 AR_QUIET_PIPELINE=1 "
            "AR_ATTENTION_TYPE=swin AR_EMBED_DIM=64 AR_WINDOW_SIZE=8 "
            "AR_USE_SIMPLE_GATE=1 AR_USE_GCM=0 "
            f"AR_CKPT_PREFIX={ck.relative_to(ROOT)} "
            f".venv/bin/python3 train.py > {log.relative_to(ROOT)} 2>&1"
        )
        tasks.append((sid, cmd))
    with open(OUT / "tasks.psv", "w") as f:
        for name, cmd in tasks:
            assert "|" not in cmd
            f.write(f"{cmd}|{name}\n")
    print(f"wrote {len(tasks)} GT-chain tasks -> {OUT.relative_to(ROOT)}/tasks.psv")


if __name__ == "__main__":
    main()
