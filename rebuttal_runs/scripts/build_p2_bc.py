#!/usr/bin/env python3
"""Freeze P2 cells B (Qwen) and C (DC*) sources and write the C training queue.

B Qwen: reuses exp40 qwen_direct_swin checkpoints (same DC pipelines as
         exp41/challenges/phase4/blind_XXXX/predicted_params_qwen.json,
         qwen3.7-plus-2026-05-26). Selection is rebuilt on E6-B setA by
         reuse_p2_b_qwen.py; no new B training.
C DC*:  new DS-1017 agent runs restricted to the simplified skill
         (image-degradation-simulator-simple: one representative function per
         major category, no sub-types) on the E6-B setA 5 support pairs.
         Predictions live in P2_ablation/challenges/C/blind_XXXX/.
         Then plain Swin+SG, 2 epochs, batch 16, LR 5e-4, seed 42, E6-B setA
         validation/checkpoint selection, same hybrid fixed-LQ test as A/D/E/F.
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
    "AR_WINDOW_SIZE=8 AR_USE_SIMPLE_GATE=1 AR_USE_GCM=0 AR_USE_COLOR_PRE=0 "
    "AR_USE_COLOR_MLP=0 AR_USE_DUAL_BRANCH=0 AR_USE_CSN=0 AR_USE_PCP=0 "
    "AR_USE_FREQMOD=0 AR_USE_CHANNEL_CURVE=0 AR_USE_COLOR_MLP_OUTPUT=0 "
    "AR_USE_SCA=0 AR_USE_GDFN=0 AR_USE_FPRO=0"
)

ALLOWED = {
    "blur_gaussian", "noise_gaussian_RGB", "compression_jpeg",
    "brightness_brighten_shfit_RGB", "brightness_darken_shfit_RGB",
    "contrast_strengthen_scale", "contrast_weaken_scale",
    "saturate_strengthen_HSV", "saturate_weaken_HSV",
    "oversharpen", "pixelate", "quantization_median",
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def norm_pipeline(steps):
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

    qwen_rows = []
    for sid in SID:
        qp = ROOT / f"exp41/challenges/phase4/{sid}/predicted_params_qwen.json"
        qd = json.load(open(qp))
        pipe = norm_pipeline(qd["pipeline"])
        assert pipe, sid
        (params_dir / f"B_{sid}.json").write_text(
            json.dumps({"pipeline": pipe}, indent=2), encoding="utf-8")
        qwen_rows.append({
            "scenario_id": sid, "pipeline": [[s["function"], s["severity"]] for s in pipe],
            "source": str(qp.relative_to(ROOT)), "source_sha256": sha_file(qp),
            "qwen_model": qd.get("analysis", {}).get("model"),
        })

    c_rows = []
    for sid in SID:
        cp = P2 / "challenges" / "C" / sid / "predicted_params.json"
        cd = json.load(open(cp))
        pipe = norm_pipeline(cd["pipeline"])
        assert pipe, sid
        funcs = [s["function"] for s in pipe]
        assert all(f in ALLOWED for f in funcs), (sid, funcs)
        assert len(pipe) <= 3, sid
        (params_dir / f"C_{sid}.json").write_text(
            json.dumps({"pipeline": pipe}, indent=2), encoding="utf-8")
        c_rows.append({
            "scenario_id": sid, "pipeline": [[s["function"], s["severity"]] for s in pipe],
            "source": str(cp.relative_to(ROOT)), "source_sha256": sha_file(cp),
            "dc_verdict": cd.get("analysis", {}).get("verdict"),
            "agent": "DS-1017 coarse blind-ID (simplified skill)",
        })

    tasks = []
    for sid in SID:
        params = params_dir / f"C_{sid}.json"
        ckpt = P2 / "experiments" / "C" / sid
        log = P2 / "logs" / f"C_{sid}.log"
        cmd = (f"CUDA_VISIBLE_DEVICES=GPU_ID AR_PARAMS_PATH={params} "
               f"AR_VAL_PARAMS_PATH={params} AR_CHALLENGE_DIR={E6B}/challenges/{sid}_setA "
               f"{TRAIN_ENV} AR_CKPT_PREFIX={ckpt} .venv/bin/python3 train.py > {log} 2>&1")
        tasks.append((f"C_{sid}", cmd))
    with open(P2 / "tasks_c.psv", "w") as f:
        for name, cmd in tasks:
            assert "|" not in cmd
            f.write(f"{cmd}|{name}\n")

    manifest_path = P2 / "manifest.json"
    man = json.load(open(manifest_path))
    b = man["cells"]["B_qwen"]
    b.update({
        "status": "reuse",
        "runs": 0,
        "dc": "original-paper Qwen protocol; qwen3.7-plus-2026-05-26",
        "protocol_source": "exp37/scripts/qwen_blind_id.py",
        "dc_input_support": "exp41 challenge support pairs (2 pairs), not setA",
        "source_training": "exp40/experiments/qwen_direct_swin_blind_* (24 runs, 4 checkpoints each)",
        "selection": "best mean PSNR on the E6-B setA 5 support pairs among steps 3773/7546/11319/15092",
        "selection_file": "selection/selection_B_qwen.jsonl",
        "selection_file_sha256": hashlib.sha256(
            (P2 / "selection/selection_B_qwen.jsonl").read_bytes()).hexdigest(),
        "provenance_note": (
            "weights reused from the original-paper Qwen runs; model.py/prepare.py unchanged "
            "since exp40 and the train.py diff is validation/metrics-only. exp40 seeded torch "
            "only (workers not explicitly seeded); P2 A/C/D seed all RNGs, so B is one "
            "historical draw of the same training protocol."),
        "dc_rows": qwen_rows,
    })
    man["cells"]["C_dc_star"] = {
        "status": "training",
        "runs": 24,
        "dc": "new DS-1017 agent + simplified skill coarse pool: one representative "
              "function per major category, no sub-types (paper DC* configuration)",
        "protocol_source": ".claude/skills/image-degradation-simulator-simple/SKILL.md",
        "dc_input_support": "E6-B setA 5 support pairs (DIV2K_train); agents had no GT access",
        "selection": "best support PSNR on the 5 setA pairs (same as E6-B/P2 A/D)",
        "dc_rows": c_rows,
    }
    man["b_c_protocol_note"] = (
        "B reuses exp40 Qwen checkpoints (same DC, Swin+SG, 2ep/batch16/LR5e-4/L1) with P2 setA "
        "support re-selection; C retrains with the DS-1017 P2 protocol and a coarse DC produced "
        "by new DS-1017 agent runs restricted to the simplified skill's representative-function "
        "pool on the same setA supports. B's DC input uses the original-paper exp41 challenge "
        "supports; B/C comparisons disclose that. C vs D differs only in the perception pool "
        "granularity (coarse categories vs fine DS-1017 DC), with the same architecture, budget, "
        "support and test protocol.")
    json.dump(man, open(manifest_path, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {len(tasks)} C tasks -> {P2 / 'tasks_c.psv'}")
    print("C pipelines:")
    for r in c_rows:
        print(" ", r["scenario_id"], r["pipeline"], r["dc_verdict"])


if __name__ == "__main__":
    main()
