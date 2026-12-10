#!/usr/bin/env python3
"""Build training tasks for the deterministic setA controller's chosen chains."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQ = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS/nonllm_seta"
SCEN = [f"blind_{i:04d}" for i in range(1, 25)]


def main():
    summary = json.load(open(REQ / "nonllm_summary.json"))
    (REQ / "logs").mkdir(exist_ok=True)
    (REQ / "experiments").mkdir(exist_ok=True)
    tasks = []
    for r in summary:
        sid = r["scenario_id"]
        if r.get("status") != "ok" or not r.get("chosen_pipeline"):
            continue
        pipeline = [{"function": f, "severity": int(s)} for f, s in r["chosen_pipeline"]]
        p = REQ / "params" / f"{sid}_chosen.json"
        p.write_text(json.dumps({"pipeline": pipeline}, indent=2), encoding="utf-8")
        ch = ROOT / f"rebuttal_runs/E6B_full24/challenges/{sid}_setA"
        ck = REQ / "experiments" / sid
        log = REQ / "logs" / f"{sid}_train.log"
        cmd = (
            "CUDA_VISIBLE_DEVICES=GPU_ID "
            f"AR_PARAMS_PATH={p.relative_to(ROOT)} "
            f"AR_VAL_PARAMS_PATH={p.relative_to(ROOT)} "
            f"AR_CHALLENGE_DIR={ch.relative_to(ROOT)} "
            "AR_EPOCH_BUDGET=2 AR_LEARNING_RATE=0.0005 AR_BATCH_SIZE=16 AR_LOSS_FN=l1 "
            "AR_SEED=42 AR_SKIP_FINAL_VAL=1 AR_QUIET_PIPELINE=1 "
            "AR_ATTENTION_TYPE=swin AR_EMBED_DIM=64 AR_WINDOW_SIZE=8 "
            "AR_USE_SIMPLE_GATE=1 AR_USE_GCM=0 "
            f"AR_CKPT_PREFIX={ck.relative_to(ROOT)} "
            f".venv/bin/python3 train.py > {log.relative_to(ROOT)} 2>&1"
        )
        tasks.append((sid, cmd))
    with open(REQ / "tasks.psv", "w") as f:
        for name, cmd in tasks:
            assert "|" not in cmd
            f.write(f"{cmd}|{name}\n")
    print(f"wrote {len(tasks)} non-LLM tasks")


if __name__ == "__main__":
    main()
