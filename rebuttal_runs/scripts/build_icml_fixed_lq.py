#!/usr/bin/env python3
"""Materialize one canonical fixed-LQ test set for all 24 DS-1017 scenarios.

Uses the locked python3.10 environment and the project simulator with the same
seed rule as eval_checkpoint.make_lq(sid, "{ds}/{image}", "test-lq-v1", "v1").
Every scenario/dataset/image LQ is written once with a pixel SHA256 manifest so
all later evaluations share byte-identical inputs.
"""
import argparse
import hashlib
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS/fixed_lq"
SCEN = [f"blind_{i:04d}" for i in range(1, 25)]
sys.path.insert(0, str(ROOT))
from x_distortion import add_distortion  # noqa: E402

try:
    from numba import njit

    @njit()
    def seed_numba(s):
        np.random.seed(s)
except Exception:
    def seed_numba(s):
        pass


def stable_seed(*parts):
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:16], 16) % (2 ** 32)


def sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).hexdigest()


def pipeline(sid):
    d = json.load(open(ROOT / f"exp41/degradation_gt/{sid}_params.json"))
    return [(s["function"], int(s["severity"])) for s in d["pipeline"]]


def one(args):
    sid, ds, path = args
    dst = OUT / sid / ds / f"{Path(path).stem}.png"
    if dst.exists():
        arr = np.array(Image.open(dst).convert("RGB"), dtype=np.uint8)
        return {"scenario_id": sid, "dataset": ds, "image_id": Path(path).stem,
                "lq": str(dst.relative_to(ROOT)), "lq_sha256": sha(arr),
                "cached": True}
    clean = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    seed = stable_seed(sid, f"{ds}/{Path(path).stem}", "test-lq-v1", "v1")
    random.seed(seed)
    np.random.seed(seed)
    try:
        seed_numba(seed)
    except Exception:
        pass
    img = clean.copy()
    for fn, sev in pipeline(sid):
        img = add_distortion(img, severity=sev, distortion_name=fn)
    lq = np.uint8(np.clip(img, 0, 255))
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lq).save(dst, compress_level=1)
    return {"scenario_id": sid, "dataset": ds, "image_id": Path(path).stem,
            "clean": str(Path(path).relative_to(ROOT)),
            "clean_sha256": sha(clean), "lq": str(dst.relative_to(ROOT)),
            "lq_sha256": sha(lq), "cached": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for sid in SCEN:
        for ds, d in (("DIV2K", ROOT / "datasets/DIV2K/DIV2K_valid_HR"),
                      ("LSDIR", ROOT / "datasets/LSDIR/val1/HR/val")):
            for p in sorted(d.glob("*.png")):
                jobs.append((sid, ds, str(p)))
    print(f"jobs {len(jobs)}", flush=True)
    with Pool(args.workers) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    rows.sort(key=lambda r: (r["scenario_id"], r["dataset"], r["image_id"]))
    manifest = {
        "protocol": "canonical fixed LQ: make_lq(sid, '{ds}/{image}', 'test-lq-v1', 'v1')",
        "environment": sys.version,
        "n": len(rows),
        "counts": {"DIV2K": sum(r["dataset"] == "DIV2K" for r in rows),
                   "LSDIR": sum(r["dataset"] == "LSDIR" for r in rows)},
        "rows": rows,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    by = {}
    for r in rows:
        by.setdefault(r["scenario_id"], {}).setdefault(r["dataset"], []).append(r)
    for sid, d in by.items():
        (OUT / sid / "manifest.json").write_text(
            json.dumps({"scenario_id": sid, "datasets": d}, indent=2, ensure_ascii=False),
            encoding="utf-8")
    print(f"done {len(rows)} images -> {OUT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
