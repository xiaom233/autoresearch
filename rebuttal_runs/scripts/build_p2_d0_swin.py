#!/usr/bin/env python3
"""P2 cell D0: DS-1017 fine DC + plain Swin (no SimpleGate).

The RS ablation control must be the vanilla Swin backbone: SimpleGate is one of
the components the RS strategy can select, not a default. D0 therefore reuses
the DS-1017 E6-B setA R0 DC exactly (same as cell D), trains plain Swin
(AR_USE_SIMPLE_GATE=0), and uses the same P2 training/test protocol.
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


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def norm(steps):
    out = []
    for s in steps:
        if isinstance(s, str):
            fn, sev = s.rsplit(":", 1)
            out.append({"function": fn.strip(), "severity": int(sev)})
        else:
            out.append({"function": s["function"], "severity": int(s["severity"])})
    return out


def main():
    params_dir = P2 / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid in SID:
        dp = P2 / "params" / f"D_{sid}.json"
        dpipe = norm(json.load(open(dp))["pipeline"])
        src = E6B / "challenges" / f"{sid}_setA" / "predicted_params.json"
        epipe = norm(json.load(open(src))["pipeline"])
        assert dpipe == epipe, f"{sid}: D params are not the DS-1017 E6-B setA DC"
        (params_dir / f"D0_{sid}.json").write_text(
            json.dumps({"pipeline": dpipe}, indent=2), encoding="utf-8")
        rows.append({
            "scenario_id": sid,
            "pipeline": [[s["function"], s["severity"]] for s in dpipe],
            "dc_source": str(src.relative_to(ROOT)),
            "dc_source_sha256": sha_file(src),
            "dc_origin": "DS-1017 agent, E6-B setA R0 (fine vocabulary)",
        })

    tasks = []
    for sid in SID:
        params = params_dir / f"D0_{sid}.json"
        ckpt = P2 / "experiments" / "D0" / sid
        log = P2 / "logs" / f"D0_{sid}.log"
        cmd = (f"CUDA_VISIBLE_DEVICES=GPU_ID AR_PARAMS_PATH={params} "
               f"AR_VAL_PARAMS_PATH={params} AR_CHALLENGE_DIR={E6B}/challenges/{sid}_setA "
               f"{TRAIN_ENV} AR_CKPT_PREFIX={ckpt} .venv/bin/python3 train.py > {log} 2>&1")
        tasks.append((f"D0_{sid}", cmd))
    with open(P2 / "tasks_d0.psv", "w") as f:
        for name, cmd in tasks:
            assert "|" not in cmd
            f.write(f"{cmd}|{name}\n")

    mp = P2 / "manifest.json"
    man = json.load(open(mp))
    man["cells"]["D0_swin"] = {
        "status": "training",
        "runs": 24,
        "dc": "DS-1017 E6-B setA R0 fine DC (identical to cell D)",
        "architecture": "plain Swin, no SimpleGate (embed64, ws8, Direct)",
        "protocol": "same P2 training/validation/test as A-F",
        "dc_rows": rows,
    }
    man["rs_control_note"] = (
        "RS ablation control D0 uses plain Swin without SimpleGate: SG is a component "
        "the RS strategy selects, not a default. D0's DC is the DS-1017 E6-B setA R0 "
        "prediction (same as D), not the old exp40/exp41 preview DC.")
    json.dump(man, open(mp, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {len(tasks)} D0 tasks -> {P2 / 'tasks_d0.psv'}")
    print("D0 fully matches DS-1017 E6-B setA DC for all 24 scenarios")


if __name__ == "__main__":
    main()
