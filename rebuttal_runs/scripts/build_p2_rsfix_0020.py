#!/usr/bin/env python3
"""Corrected-RS sensitivity for blind_0020 on its R1 DC.

The as-implemented RS policy chose Swin+SG+ColorPre for blind_0020 even after
the R1 reflection corrected the DC to blur_glass:3 + contrast_weaken_stretch:4;
ColorPre was worse than plain Swin. Two controls on the same R1 DC:
  RSfix_0020_swin: plain Swin (no SG, no module)
  RSfix_0020_gcm:  Swin+SG+FiLM-GCM (the rule-consistent contrast+structured choice)
Compare with the existing F run blind_0020_setA_R1 (Swin+SG+ColorPre, 18.183 dB).
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
E6B = ROOT / "rebuttal_runs/E6B_full24"
SID = "blind_0020"

BASE = ("AR_EPOCH_BUDGET=2 AR_LEARNING_RATE=0.0005 AR_BATCH_SIZE=16 AR_LOSS_FN=l1 "
        "AR_SEED=42 AR_SKIP_FINAL_VAL=1 AR_ATTENTION_TYPE=swin AR_EMBED_DIM=64 "
        "AR_WINDOW_SIZE=8 AR_USE_COLOR_PRE=0 AR_USE_COLOR_MLP=0 AR_USE_DUAL_BRANCH=0 "
        "AR_USE_CSN=0 AR_USE_PCP=0 AR_USE_FREQMOD=0 AR_USE_CHANNEL_CURVE=0 "
        "AR_USE_COLOR_MLP_OUTPUT=0 AR_USE_SCA=0 AR_USE_GDFN=0 AR_USE_FPRO=0")
CONFIGS = {
    "swin": BASE + " AR_USE_SIMPLE_GATE=0 AR_USE_GCM=0",
    "gcm": BASE + " AR_USE_SIMPLE_GATE=1 AR_USE_GCM=1",
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    src = E6B / "challenges" / f"{SID}_setA" / "predicted_params_R1.json"
    pipeline = [{"function": s["function"], "severity": int(s["severity"])}
                for s in json.load(open(src))["pipeline"]]
    rows = []
    tasks = []
    for name, env in CONFIGS.items():
        tag = f"RSfix_{SID}_{name}"
        params = P2 / "params" / f"{tag}.json"
        params.write_text(json.dumps({"pipeline": pipeline}, indent=2), encoding="utf-8")
        ckpt = P2 / "experiments" / "RSfix" / f"{SID}_{name}"
        log = P2 / "logs" / f"{tag}.log"
        cmd = (f"CUDA_VISIBLE_DEVICES=GPU_ID AR_PARAMS_PATH={params} "
               f"AR_VAL_PARAMS_PATH={params} AR_CHALLENGE_DIR={E6B}/challenges/{SID}_setA "
               f"{env} AR_CKPT_PREFIX={ckpt} .venv/bin/python3 train.py > {log} 2>&1")
        tasks.append((tag, cmd))
        rows.append({"run": tag, "config": name, "pipeline": pipeline,
                     "dc_source": str(src.relative_to(ROOT)),
                     "dc_source_sha256": sha_file(src)})
    with open(P2 / "tasks_rsfix0020.psv", "w") as f:
        for name, cmd in tasks:
            assert "|" not in cmd
            f.write(f"{cmd}|{name}\n")
    mp = P2 / "manifest.json"
    man = json.load(open(mp))
    man["cells"]["RSfix_0020"] = {
        "status": "training",
        "scenario": SID,
        "dc": "E6-B setA R1 corrected DC: blur_glass:3 + contrast_weaken_stretch:4",
        "runs": rows,
        "note": "corrected-RS sensitivity after the as-implemented policy chose "
                "Swin+SG+ColorPre (F run, 18.183 dB DIV2K) on a glass+stretch scene.",
    }
    json.dump(man, open(mp, "w"), indent=2, ensure_ascii=False)
    print("wrote", len(tasks), "tasks ->", P2 / "tasks_rsfix0020.psv")
    print("pipeline", pipeline)


if __name__ == "__main__":
    main()
