#!/usr/bin/env python3
"""P2 cells A0/B0/C0: plain Swin (no SimpleGate) fixed backbone.

A0 Random: frozen random pipelines (same as A).
B0 Qwen:   original-paper Qwen DC (same as B).
C0 DC*:    new DS-1017 coarse-vocabulary DC (same as C).
All use the same P2 training/validation/test protocol; only the SG flag differs
from A/B/C. SimpleGate is credited to the RS strategy, not treated as default.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
E6B = ROOT / "rebuttal_runs/E6B_full24"
SID = [f"blind_{i:04d}" for i in range(1, 25)]

TRAIN_ENV = (
    "AR_EPOCH_BUDGET=2 AR_LEARNING_RATE=0.0005 AR_BATCH_SIZE=16 AR_LOSS_FN=l1 "
    "AR_SEED=42 AR_SKIP_FINAL_VAL=1 AR_ATTENTION_TYPE=swin AR_EMBED_DIM=64 "
    "AR_WINDOW_SIZE=8 AR_USE_SIMPLE_GATE=0 AR_USE_GCM=0 AR_USE_COLOR_PRE=0 "
    "AR_USE_COLOR_MLP=0 AR_USE_DUAL_BRANCH=0 AR_USE_CSN=0 AR_USE_PCP=0 "
    "AR_USE_FREQMOD=0 AR_USE_CHANNEL_CURVE=0 AR_USE_COLOR_MLP_OUTPUT=0 "
    "AR_USE_SCA=0 AR_USE_GDFN=0 AR_USE_FPRO=0"
)

CELLS = {
    "A0": ("A", "frozen random pipelines (same as A)"),
    "B0": ("B", "original-paper Qwen DC (same as B)"),
    "C0": ("C", "new DS-1017 coarse-vocabulary DC (same as C)"),
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    params_dir = P2 / "params"
    rows = {}
    for cell, (src_cell, desc) in CELLS.items():
        rows[cell] = []
        for sid in SID:
            src = params_dir / f"{src_cell}_{sid}.json"
            if not src.exists():
                raise FileNotFoundError(src)
            pipe = json.load(open(src))["pipeline"]
            dst = params_dir / f"{cell}_{sid}.json"
            dst.write_text(json.dumps({"pipeline": pipe}, indent=2), encoding="utf-8")
            rows[cell].append({
                "scenario_id": sid,
                "pipeline": [[s["function"], int(s["severity"])] for s in pipe],
                "dc_source": str(src.relative_to(ROOT)),
                "dc_source_sha256": sha_file(src),
                "dc": desc,
            })

    tasks = []
    for cell in ("A0", "B0", "C0"):
        for sid in SID:
            params = params_dir / f"{cell}_{sid}.json"
            ckpt = P2 / "experiments" / cell / sid
            log = P2 / "logs" / f"{cell}_{sid}.log"
            cmd = (f"CUDA_VISIBLE_DEVICES=GPU_ID AR_PARAMS_PATH={params} "
                   f"AR_VAL_PARAMS_PATH={params} AR_CHALLENGE_DIR={E6B}/challenges/{sid}_setA "
                   f"{TRAIN_ENV} AR_CKPT_PREFIX={ckpt} .venv/bin/python3 train.py > {log} 2>&1")
            tasks.append((f"{cell}_{sid}", cmd))
    with open(P2 / "tasks_abc0.psv", "w") as f:
        for name, cmd in tasks:
            assert "|" not in cmd
            f.write(f"{cmd}|{name}\n")

    mp = P2 / "manifest.json"
    man = json.load(open(mp))
    for cell, (_src, desc) in CELLS.items():
        man["cells"][f"{cell}_{'random' if cell=='A0' else 'qwen' if cell=='B0' else 'dc_star'}_swin"] = {
            "status": "queued (after D0)",
            "runs": 24,
            "dc": desc,
            "architecture": "plain Swin, no SimpleGate (embed64, ws8, Direct)",
            "protocol": "same P2 training/validation/test as A-F/D0",
            "dc_rows": rows[cell],
        }
    man["rs_control_note"] = (
        "Plain-Swin fixed backbone cells A0/B0/C0/D0 remove SimpleGate from the fixed "
        "baseline; SG is credited to the RS strategy. All DC sources are the same as "
        "A/B/C/D (D uses the DS-1017 E6-B setA R0 fine DC, not the old preview DC).")
    json.dump(man, open(mp, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {len(tasks)} tasks -> {P2 / 'tasks_abc0.psv'}")


if __name__ == "__main__":
    main()
