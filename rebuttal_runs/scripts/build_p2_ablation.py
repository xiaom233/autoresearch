#!/usr/bin/env python3
"""Freeze the P2 DS-1017 six-cell ablation manifest and training queue.

Cells:
  A Random: frozen random pipeline (balanced 1/2/3 steps), plain Swin+SG, 24 runs.
  B Qwen: blocked (no original Qwen protocol generator / API ID log).
  C DC*: blocked (no coarse DC*/ADP implementation in repo).
  D DC: DS-1017 R0 DC + plain Swin+SG; 21 scenarios reuse E6-B setA R0 (identical
         config/DC/support/seed), 3 non-default architectures retrained.
  E DC+RS: E6-B setA R0 (strategy config; reused).
  F Full loop: E6-B setA final (support-selected R0/R1; reused).
"""
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
E6B = ROOT / "rebuttal_runs/E6B_full24"
SID = [f"blind_{i:04d}" for i in range(1, 25)]
NON_DEFAULT = {"blind_0012", "blind_0018", "blind_0020"}

TRAIN_ENV = (
    "AR_EPOCH_BUDGET=2 AR_LEARNING_RATE=0.0005 AR_BATCH_SIZE=16 AR_LOSS_FN=l1 "
    "AR_SEED=42 AR_SKIP_FINAL_VAL=1 AR_ATTENTION_TYPE=swin AR_EMBED_DIM=64 "
    "AR_WINDOW_SIZE=8 AR_USE_SIMPLE_GATE=1 AR_USE_GCM=0 AR_USE_COLOR_PRE=0 "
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


def parse_log(sid):
    log = E6B / "logs" / f"{sid}_setA.log"
    txt = log.read_text(errors="ignore")
    if "TRAIN END" not in txt or "Loaded best checkpoint" not in txt:
        raise RuntimeError(f"incomplete R0 log: {log}")
    import re
    meta = json.loads(re.search(r"=== EXP_META: (\{.*?\}) ===", txt, re.S).group(1))
    step = int(re.search(r"Loaded best checkpoint: step (\d+)", txt).group(1))
    psnr = float(re.search(r"Loaded best checkpoint: step \d+ \(Set14 PSNR_RGB=([0-9.]+)", txt).group(1))
    ck = E6B / "experiments" / f"{sid}_setA" / "checkpoints" / f"{sid}_setA_step{step}.pt"
    if not ck.exists():
        raise FileNotFoundError(ck)
    pipeline = json.load(open(E6B / "challenges" / f"{sid}_setA" / "predicted_params.json"))["pipeline"]
    return {
        "run_id": f"P2_E_{sid}_setA_R0", "scenario_id": sid, "support_set": "setA",
        "checkpoint": str(ck.relative_to(ROOT)), "checkpoint_sha256": sha_file(ck),
        "checkpoint_step": step, "support_psnr": psnr,
        "predicted_pipeline": [[s["function"], int(s["severity"])] for s in pipeline],
        "exp_meta": meta, "cell": "E_dc_rs",
    }


def main():
    sys.path.insert(0, str(ROOT))
    from blind_challenge import generate_random_pipeline  # noqa: E402

    for d in ("params", "experiments/A", "experiments/D", "logs", "selection", "metrics"):
        (P2 / d).mkdir(parents=True, exist_ok=True)

    # A: balanced 1/2/3-step random pipelines, frozen seeds
    random_rows = []
    for i, sid in enumerate(SID, 1):
        n = [1, 2, 3][(i - 1) % 3]
        seed = 2026120300 + i
        random.seed(seed)
        pipe = generate_random_pipeline(num_degs=n)
        pipeline = [{"function": s["function"], "severity": int(s["severity"])} for s in pipe]
        assert 1 <= len(pipeline) <= 3 and len({s["function"] for s in pipeline}) == len(pipeline)
        params = {"pipeline": pipeline}
        (P2 / "params" / f"A_{sid}.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
        random_rows.append({"scenario_id": sid, "num_degs": n, "seed": seed,
                            "pipeline": [[s["function"], s["severity"]] for s in pipeline]})

    # D params: copy the R0 DC for every scenario (only 3 need training)
    d_rows = []
    for sid in SID:
        src = E6B / "challenges" / f"{sid}_setA" / "predicted_params.json"
        d = json.load(open(src))
        pipeline = [{"function": s["function"], "severity": int(s["severity"])} for s in d["pipeline"]]
        (P2 / "params" / f"D_{sid}.json").write_text(json.dumps({"pipeline": pipeline}, indent=2),
                                                     encoding="utf-8")
        d_rows.append({"scenario_id": sid, "pipeline": [[s["function"], s["severity"]] for s in pipeline]})

    # E selection: E6-B setA R0 (24). F: E6-B setA final (24).
    e_sel = []
    support_hashes = {}
    for sid in SID:
        e_sel.append(parse_log(sid))
        man = E6B / "challenges" / f"{sid}_setA" / "support_manifest.json"
        support_hashes[sid] = sha_file(man)
    with open(P2 / "selection" / "E_dc_rs.jsonl", "w") as f:
        for r in e_sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    f_sel = []
    for line in open(E6B / "selection_final.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("support_set") == "setA":
            r = dict(r)
            r["cell"] = "F_full"
            f_sel.append(r)
    assert len(f_sel) == 24
    with open(P2 / "selection" / "F_full.jsonl", "w") as f:
        for r in f_sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # D selection placeholder: 21 reuse E rows, 3 pending new D runs
    with open(P2 / "selection" / "D_dc_reuse.jsonl", "w") as f:
        for r in e_sel:
            if r["scenario_id"] not in NON_DEFAULT:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # training queue: pilots first (A blind_0001, D blind_0012), then remaining A + D
    tasks = []

    def add(cell, sid, params, ckpt_dir, log):
        cmd = (f"CUDA_VISIBLE_DEVICES=GPU_ID AR_PARAMS_PATH={params} AR_VAL_PARAMS_PATH={params} "
               f"AR_CHALLENGE_DIR={E6B}/challenges/{sid}_setA {TRAIN_ENV} "
               f"AR_CKPT_PREFIX={ckpt_dir} .venv/bin/python3 train.py > {log} 2>&1")
        tasks.append((f"{cell}_{sid}", cmd))

    a_rest = []
    for r in random_rows:
        sid = r["scenario_id"]
        item = (f"A_{sid}", f"AR_PARAMS_PATH={P2}/params/A_{sid}.json")
        if sid == "blind_0001":
            add("A", sid, f"{P2}/params/A_{sid}.json", f"{P2}/experiments/A/{sid}",
                f"{P2}/logs/A_{sid}.log")
        else:
            a_rest.append(sid)
    d_rest = []
    for sid in sorted(NON_DEFAULT):
        if sid == "blind_0012":
            add("D", sid, f"{P2}/params/D_{sid}.json", f"{P2}/experiments/D/{sid}",
                f"{P2}/logs/D_{sid}.log")
        else:
            d_rest.append(sid)
    for sid in a_rest:
        add("A", sid, f"{P2}/params/A_{sid}.json", f"{P2}/experiments/A/{sid}",
            f"{P2}/logs/A_{sid}.log")
    for sid in d_rest:
        add("D", sid, f"{P2}/params/D_{sid}.json", f"{P2}/experiments/D/{sid}",
            f"{P2}/logs/D_{sid}.log")

    with open(P2 / "tasks.psv", "w") as f:
        for name, cmd in tasks:
            assert "|" not in cmd
            f.write(f"{cmd}|{name}\n")

    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "task": "P2 DS-1017 six-cell ablation",
        "frozen_at_utc": "2026-12-03",
        "source_commit": commit,
        "model_version": "DS-1017 (deepseek-flash)",
        "support": {
            "experiment": "E6-B full24 setA",
            "pairs_per_scenario": 5,
            "source": "DIV2K_train random supports (per-scenario setA)",
            "support_manifest_sha256": support_hashes,
            "note": "all cells for a scenario share the same 5 support pairs and the same test LQ",
        },
        "training": {
            "entrypoint": "train.py",
            "epoch_budget": 2, "batch_size": 16, "lr": 5e-4, "loss": "l1", "seed": 42,
            "arch_A_D": "swin + SimpleGate, embed64, ws8, Direct",
            "checkpoint_selection": "best support PSNR on the 5 setA pairs (same as E6-B)",
        },
        "test": {
            "protocol": "hybrid fixed-LQ (7 scenarios materialized) + VGG-LPIPS",
            "images": "24 scenarios x (DIV2K 100 + LSDIR 250)",
            "metric_version": "psnr_rgb_v1|ssim_gauss11x11_s1.5|hybrid_fixed7|lpips_vgg",
        },
        "cells": {
            "A_random": {"status": "training", "runs": 24, "dc": "frozen random pipelines",
                          "pipelines": random_rows},
            "B_qwen": {"status": "blocked",
                        "reason": "no original Qwen protocol generator / API model ID log available; "
                                  "old Qwen predictions use exp41 DIV2K_valid supports, not setA"},
            "C_dcstar": {"status": "blocked",
                          "reason": "no coarse DC*/ADP implementation in repo; task card forbids self-inventing"},
            "D_dc": {"status": "training/reuse", "new_training": sorted(NON_DEFAULT),
                      "reuse": "21 scenarios identical to E6-B setA R0 (plain Swin+SG)",
                      "dc": d_rows},
            "E_dc_rs": {"status": "reuse", "source": "E6-B setA R0", "runs": 24,
                         "selection": str((P2 / "selection/E_dc_rs.jsonl").relative_to(ROOT))},
            "F_full": {"status": "reuse", "source": "E6-B setA final (support-selected R0/R1)",
                        "runs": 24, "selection": str((P2 / "selection/F_full.jsonl").relative_to(ROOT))},
        },
        "reuse_proof": {"E_selection_sha256": sha_file(P2 / "selection/E_dc_rs.jsonl"),
                         "F_selection_sha256": sha_file(P2 / "selection/F_full.jsonl")},
    }
    (P2 / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"tasks": len(tasks), "random_pipelines": len(random_rows),
                      "non_default_D": sorted(NON_DEFAULT),
                      "output": str(P2)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
