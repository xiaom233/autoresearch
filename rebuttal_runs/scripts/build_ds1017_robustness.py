#!/usr/bin/env python3
"""Setup DS-1017 robustness follow-up: E6-A rep3 and E6-B setC.

E6-A rep3 reuses the exact rep1/rep2 five support pairs (hardlinks to exp41
sources; no GT params, no prior predictions in the challenge dir).
E6-B setC independently samples five DIV2K_train images per scenario with a
new fixed seed and materializes support LQ with the scenario's GT pipeline.
GT info stays in support_plan_gt_setC.json (chmod 600), never in challenges.
"""
import hashlib
import json
import os
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))
from eval_checkpoint import load_rgb, make_lq  # noqa: E402

E6A = ROOT / "rebuttal_runs/E6A_full24"
E6B = ROOT / "rebuttal_runs/E6B_full24"
SRC = ROOT / "exp41/challenges/phase4"
POOL = ROOT / "datasets/DIV2K/DIV2K_train_HR"
SCENARIOS = [f"blind_{i:04d}" for i in range(1, 25)]
FILES = (["clean.png", "degraded.png"]
         + [f"clean_{i}.png" for i in range(5)]
         + [f"degraded_{i}.png" for i in range(5)])
SEED_C = 20261208
LQ_SALT = "e6b-full-v1"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def stable_seed(*parts):
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:16], 16) % (2 ** 32)


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def setup_rep3():
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "source": str(SRC.relative_to(ROOT)),
              "note": "rep3 support files hardlinked from exp41; no predictions copied",
              "runs": {}}
    for sid in SCENARIOS:
        name = f"{sid}_rep3"
        d = E6A / "challenges" / name
        if d.exists() and any(d.iterdir()):
            sys.exit(f"refusing to overwrite non-empty {d}")
        src = SRC / sid
        missing = [n for n in FILES if not (src / n).exists()]
        if missing:
            sys.exit(f"{sid}: missing source {missing}")
        d.mkdir(parents=True, exist_ok=True)
        src_h = {n: sha(src / n) for n in FILES}
        for n in FILES:
            link_or_copy(src / n, d / n)
        dst_h = {n: sha(d / n) for n in FILES}
        if dst_h != src_h:
            sys.exit(f"{name}: hash mismatch after copy")
        manifest = {
            "scenario_id": sid, "rep": "rep3",
            "source": "same support set as rep1/rep2 (exp41 phase4)",
            "pairs": [{"index": i, "clean_sha256": src_h[f"clean_{i}.png"],
                       "degraded_sha256": src_h[f"degraded_{i}.png"]}
                      for i in range(5)],
            "aliases": {"clean.png": src_h["clean.png"],
                        "degraded.png": src_h["degraded.png"]},
        }
        (d / "support_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        report["runs"][name] = {"support_manifest_sha256": sha(d / "support_manifest.json"),
                                "pairs": 5}
        print(f"[ok] {name}", flush=True)
    return report


def setup_setc():
    imgs = sorted(POOL.glob("*.png"))
    if len(imgs) < 5:
        sys.exit(f"support pool too small: {len(imgs)}")
    plan = {"created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED_C,
            "pool": str(POOL.relative_to(ROOT)),
            "sampling": "random.Random(stable_seed(SEED_C,sid,'setC')).sample(pool,5); overlap allowed",
            "lq_salt": LQ_SALT,
            "scenarios": {}}
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "seed": SEED_C, "runs": {}}
    ids = {}
    for sid in SCENARIOS:
        name = f"{sid}_setC"
        d = E6B / "challenges" / name
        if d.exists() and any(d.iterdir()):
            sys.exit(f"refusing to overwrite non-empty {d}")
        pipe = json.load(open(ROOT / f"exp41/degradation_gt/{sid}_params.json"))["pipeline"]
        rng = random.Random(stable_seed(SEED_C, sid, "setC"))
        picked = rng.sample(imgs, 5)
        ids[name] = {p.stem for p in picked}
        d.mkdir(parents=True, exist_ok=True)
        pairs = []
        for i, srcp in enumerate(picked):
            clean = load_rgb(srcp)
            lq = make_lq(clean, sid, f"setC/{srcp.stem}", pipe, LQ_SALT)
            cpath, lpath = d / f"clean_{i}.png", d / f"degraded_{i}.png"
            link_or_copy(srcp, cpath)
            Image.fromarray(np.asarray(lq, dtype=np.uint8)).save(lpath, compress_level=1)
            pairs.append({"index": i, "image_id": srcp.stem,
                          "source": str(srcp.relative_to(ROOT)),
                          "clean_sha256": sha(cpath), "degraded_sha256": sha(lpath)})
        link_or_copy(d / "clean_0.png", d / "clean.png")
        link_or_copy(d / "degraded_0.png", d / "degraded.png")
        manifest = {"scenario_id": sid, "set": "setC",
                    "sampling_seed": stable_seed(SEED_C, sid, "setC"),
                    "pairs": pairs,
                    "aliases": {"clean.png": pairs[0]["clean_sha256"],
                                "degraded.png": pairs[0]["degraded_sha256"]}}
        (d / "support_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        plan["scenarios"][sid] = {"pipeline": pipe, "setC": pairs}
        report["runs"][name] = {"support_manifest_sha256": sha(d / "support_manifest.json"),
                                "pairs": 5, "image_ids": [p.stem for p in picked]}
        print(f"[ok] {name}: {[p.stem for p in picked]}", flush=True)
    gtpath = E6B / "support_plan_gt_setC.json"
    gtpath.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    os.chmod(gtpath, 0o600)
    return report


def main():
    rep3 = setup_rep3()
    setc = setup_setc()
    out = {"e6a_rep3": rep3, "e6b_setc": setc}
    path = ROOT / "rebuttal_runs/DS1017_ROBUSTNESS_setup.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] 48 challenge dirs; setup report -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
