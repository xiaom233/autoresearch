#!/usr/bin/env python3
"""Replay blinds_0014 candidate pipelines on held-out DIV2K/LSDIR.

Stage 1: generate canonical GT LQ (full image, make_lq seed v1) and fixed
512x512 HQ crops; extract GT features.
Stage 2: simulate every unique candidate pipeline on the HQ crops (3 fixed
seeds for blur_glass/blur_motion) and extract paired features.

Outputs under rebuttal_runs/DC_CLR_RS_VIS/exp1/: gt_features.jsonl,
features_long.jsonl, gt_lq_hashes.jsonl, replay_checks.json, cache crops.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXP1 = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/exp1"
sys.path.insert(0, str(ROOT))

from x_distortion import add_distortion  # noqa: E402

CROP = 512
MARGIN = 16
SALTS = ["v1", "v2", "v3"]
EPS = 1e-6


@njit()
def seed_numba(s):
    np.random.seed(s)


def stable_seed(*parts):
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:16], 16) % (2 ** 32)


def sha_img(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    seed_numba(seed)


def apply_pipeline(img, pipeline):
    for step in pipeline:
        img = add_distortion(img, severity=int(step["severity"]),
                             distortion_name=step["function"])
    return np.clip(np.asarray(img), 0, 255).astype(np.uint8)


def to_y(rgb):
    x = rgb.astype(np.float64)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def sobel_mag(y):
    gx = cv2.Sobel(y, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def block_boundary_vec(img):
    x = img.astype(np.float64)
    h, w, _ = x.shape
    assert h % 8 == 0 and w % 8 == 0
    scores = []
    for ch in range(3):
        c = x[:, :, ch]
        B = c.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)  # (by,bx,i,j)
        b_rows = B[:, :, 7, :].mean(-1)
        i3 = B[:, :, 3, :].mean(-1)
        i4 = B[:, :, 4, :].mean(-1)
        b_h = np.abs(b_rows[:-1, :-1] - B[1:, :-1, 0, :].mean(-1))
        i_h = np.abs(i3[:-1, :-1] - i4[:-1, :-1])
        scores.append(np.mean(b_h) / max(np.mean(i_h), 0.01))
        b_cols = B[:, :, :, 7].mean(-1)
        j3 = B[:, :, :, 3].mean(-1)
        j4 = B[:, :, :, 4].mean(-1)
        b_v = np.abs(b_cols[:-1, :-1] - B[:-1, 1:, :, 0].mean(-1))
        i_v = np.abs(j3[:-1, :-1] - j4[:-1, :-1])
        scores.append(np.mean(b_v) / max(np.mean(i_v), 0.01))
    return float(np.mean(scores))


def feature_dict(lq_crop, hq_crop):
    m = MARGIN
    hq = hq_crop[m:-m, m:-m]
    lq = lq_crop[m:-m, m:-m]
    yh, yl = to_y(hq), to_y(lq)
    r = yl - yh
    a = np.abs(r)
    if a.std() < 1e-12 or yh.std() < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(a, yh)[0, 1])
        if not np.isfinite(corr):
            corr = 0.0
    return {
        "bright_shift": float(r.mean()),
        "log_grad_ratio": float(np.log((sobel_mag(yl).mean() + EPS) /
                                       (sobel_mag(yh).mean() + EPS))),
        "log_var_ratio": float(np.log((yl.var() + 1e-12) / (yh.var() + 1e-12))),
        "resid_intensity_corr": corr,
        "block_boundary": block_boundary_vec(lq_crop[m:-m, m:-m]),
    }


def crop_spec(entry):
    return entry["crop_top"], entry["crop_left"]


def load_hq_crop(entry):
    img = np.array(Image.open(ROOT / entry["hq"]).convert("RGB"), dtype=np.uint8)
    t, l = crop_spec(entry)
    return np.ascontiguousarray(img[t:t + CROP, l:l + CROP])


# ---------------- stage 1 ----------------
def gt_worker(args):
    ds, entry, gt_pipeline, cache = args
    image_id = entry["image_id"]
    hq_crop_path = cache / "hq_crops" / ds / f"{image_id}.png"
    gt_crop_path = cache / "gt_lq_crops" / ds / f"{image_id}.png"
    hq_full = np.array(Image.open(ROOT / entry["hq"]).convert("RGB"), dtype=np.uint8)
    hq_crop = load_hq_crop(entry)
    # always rewrite the cache from the source: interrupted runs can leave
    # truncated PNGs that poison later pipeline stages
    hq_crop_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(hq_crop).save(hq_crop_path)

    seed = stable_seed("blind_0014", f"{ds}/{image_id}", "test-lq-v1", "v1")
    seed_all(seed)
    gt_full = apply_pipeline(hq_full.copy(), gt_pipeline)
    t, l = crop_spec(entry)
    gt_crop = np.ascontiguousarray(gt_full[t:t + CROP, l:l + CROP])
    gt_crop_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(gt_crop).save(gt_crop_path)

    # crop-level GT simulation should match the crop of the full-image GT
    seed_all(seed)
    gt_crop_sim = apply_pipeline(hq_crop.copy(), gt_pipeline)
    crop_equal = bool(np.array_equal(gt_crop, gt_crop_sim))
    if crop_equal:
        gt_crop = gt_crop_sim

    feats = feature_dict(gt_crop, hq_crop)
    return {
        "dataset": ds, "image_id": image_id,
        "hq_path": entry["hq"],
        "hq_crop": str(hq_crop_path.relative_to(ROOT)),
        "gt_lq_crop": str(gt_crop_path.relative_to(ROOT)),
        "gt_lq_full_sha256": sha_img(gt_full),
        "gt_lq_crop_sha256": sha_img(gt_crop),
        "crop_top": entry["crop_top"], "crop_left": entry["crop_left"],
        "crop_full_vs_crop_sim_equal": crop_equal,
        "features": feats,
    }


# ---------------- stage 2 ----------------
def candidate_job(args):
    ph, pipe_info, heldout, cache = args
    pipeline = pipe_info["pipeline"]
    pipe_compact = ",".join(f'{p["function"]}:{p["severity"]}' for p in pipeline)
    out_path = EXP1 / "features" / f"feat_{ph}.jsonl"
    if out_path.exists():
        return ph, "cached", len(out_path.read_text().splitlines())
    funcs = {p["function"] for p in pipeline}
    random_pipe = bool(funcs & {"blur_glass", "blur_motion"})
    salts = SALTS if random_pipe else ["v1"]
    rows = []
    for ds, entries in heldout.items():
        for entry in entries:
            image_id = entry["image_id"]
            hq_crop = np.array(Image.open(cache / "hq_crops" / ds / f"{image_id}.png")
                               .convert("RGB"), dtype=np.uint8)
            for salt in salts:
                seed = stable_seed("blind_0014", f"{ds}/{image_id}", "test-lq-v1", salt)
                seed_all(seed)
                lq = apply_pipeline(hq_crop.copy(), pipeline)
                rows.append({
                    "pipeline_hash": ph,
                    "pipeline_compact": pipe_compact,
                    "dataset": ds, "image_id": image_id, "salt": salt,
                    "lq_crop_sha256": sha_img(lq),
                    "features": feature_dict(lq, hq_crop),
                })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return ph, "done", len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--stage", choices=["gt", "candidates", "merge", "all"], default="all")
    args = ap.parse_args()

    (EXP1 / "features").mkdir(parents=True, exist_ok=True)
    cache = EXP1 / "cache"
    (cache / "hq_crops").mkdir(parents=True, exist_ok=True)
    (cache / "gt_lq_crops").mkdir(parents=True, exist_ok=True)
    manifest = json.load(open(EXP1 / "replay_manifest.json", encoding="utf-8"))
    gt_pipeline = manifest["gt_pipeline"]
    heldout = {"DIV2K": manifest["images"]["DIV2K"], "LSDIR": manifest["images"]["LSDIR"]}

    if args.stage in ("gt", "all"):
        jobs = [(ds, e, gt_pipeline, cache) for ds, es in heldout.items() for e in es]
        with Pool(args.workers) as pool:
            rows = pool.map(gt_worker, jobs, chunksize=8)
        with open(EXP1 / "gt_features.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n_eq = sum(r["crop_full_vs_crop_sim_equal"] for r in rows)
        print(f"GT done: {len(rows)} images, crop==full crop sim {n_eq}/{len(rows)}")

    if args.stage in ("candidates", "all"):
        pipe_cache = json.load(open(EXP1 / "pipeline_cache.json", encoding="utf-8"))
        jobs = [(ph, info, heldout, cache) for ph, info in pipe_cache.items()]
        with Pool(args.workers) as pool:
            results = pool.map(candidate_job, jobs, chunksize=1)
        done = [r for r in results if r[1] in ("done", "cached")]
        print(f"candidates: {len(done)}/{len(jobs)} pipelines")

    if args.stage in ("merge", "all"):
        rows = []
        for fp in sorted((EXP1 / "features").glob("feat_*.jsonl")):
            rows.extend(json.loads(l) for l in open(fp))
        with open(EXP1 / "features_long.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"merged features rows {len(rows)}")

        # replay checks
        checks = {}
        gt_rows = [json.loads(l) for l in open(EXP1 / "gt_features.jsonl")]
        checks["gt_images"] = len(gt_rows)
        checks["gt_crop_equals_full_crop_sim"] = {
            "equal": sum(r["crop_full_vs_crop_sim_equal"] for r in gt_rows),
            "total": len(gt_rows)}
        # GT pipeline candidate must reproduce GT crops exactly
        gt_hash = manifest["gt_pipeline_hash"]
        gt_pipe_rows = [r for r in rows if r["pipeline_hash"] == gt_hash]
        by_key = {(r["dataset"], r["image_id"], r["salt"]): r for r in gt_pipe_rows}
        mism = 0
        for g in gt_rows:
            r = by_key.get((g["dataset"], g["image_id"], "v1"))
            if r is None or r["lq_crop_sha256"] != g["gt_lq_crop_sha256"]:
                mism += 1
        checks["gt_pipeline_candidate"] = {"hash": gt_hash, "images": len(gt_rows),
                                           "lq_crop_sha_mismatch": mism}
        # same-image challenge simulator validation
        clean = np.array(Image.open(ROOT / "exp41/challenges/phase4/blind_0014/clean.png")
                         .convert("RGB"), dtype=np.uint8)
        degraded = np.array(Image.open(ROOT / "exp41/challenges/phase4/blind_0014/degraded.png")
                            .convert("RGB"), dtype=np.uint8)
        seed = stable_seed("blind_0014", "challenge/0851", "test-lq-v1", "v1")
        seed_all(seed)
        sim = apply_pipeline(clean.copy(), gt_pipeline)
        checks["challenge_same_image"] = {
            "shape_match": sim.shape == degraded.shape,
            "exact_equal": bool(np.array_equal(sim, degraded)),
            "max_abs_diff": int(np.abs(sim.astype(int) - degraded.astype(int)).max()),
            "note": "support image 0851; validation only, not evaluation",
        }
        with open(EXP1 / "replay_checks.json", "w", encoding="utf-8") as f:
            json.dump(checks, f, indent=2)
        print(json.dumps(checks["challenge_same_image"], ensure_ascii=False))


if __name__ == "__main__":
    main()
