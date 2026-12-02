#!/usr/bin/env python3
"""Evaluate selection rows on DIV2K+LSDIR using fixed LQ for 7 scenarios,
deterministic on-the-fly LQ for the other 17 (same protocol as E6-A full24)."""
import argparse
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))
from eval_checkpoint import (load_model, load_rgb, to_tensor, infer, psnr, ssim,
                             make_lq, lpips_fn)  # noqa: E402

FIX = ROOT / "rebuttal_runs/E1E2_fixed_lq"
FIXED_SCEN = {"blind_0003", "blind_0005", "blind_0017", "blind_0018",
              "blind_0020", "blind_0022", "blind_0023"}
DATASETS = {
    "DIV2K": sorted(glob.glob(str(ROOT / "datasets/DIV2K/DIV2K_valid_HR/*.png"))),
    "LSDIR": sorted(glob.glob(str(ROOT / "datasets/LSDIR/val1/HR/val/*.png"))),
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-id", type=int, required=True)
    ap.add_argument("--shard-id", type=int, default=None)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--lpips", action="store_true", help="also compute VGG-LPIPS")
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu_id)
    shard = args.shard_id if args.shard_id is not None else args.gpu_id

    rows = [json.loads(l) for l in open(args.selection) if l.strip()]
    rows = [r for i, r in enumerate(rows) if i % args.num_gpus == shard]
    fixed_cache = {}
    gt_cache = {}
    out = open(args.out, "a")
    for r in rows:
        sid = r["scenario_id"]
        model = load_model(r["exp_meta"], ROOT / r["checkpoint"])
        if sid in FIXED_SCEN:
            if sid not in fixed_cache:
                fixed_cache[sid] = json.load(open(FIX / sid / "index.json"))
            pairs = [(p["dataset"], p["image_id"], ROOT / p["clean_path"],
                      ROOT / p["lq_path"], p["lq_sha256"]) for p in fixed_cache[sid]["pairs"]]
        else:
            if sid not in gt_cache:
                gt_cache[sid] = json.load(open(ROOT / f"exp41/degradation_gt/{sid}_params.json"))["pipeline"]
            pairs = []
            for ds, paths in DATASETS.items():
                for p in paths:
                    pairs.append((ds, Path(p).stem, Path(p), None, None))
        for ds, image_id, clean_path, lq_path, lq_sha in pairs:
            clean_np = load_rgb(clean_path)
            if lq_path is not None:
                lq_np = load_rgb(lq_path)
            else:
                lq_np = make_lq(clean_np, sid, f"{ds}/{image_id}", gt_cache[sid], "v1")
                lq_sha = sha(lq_np.tobytes())
            d_t, c_t = to_tensor(lq_np), to_tensor(clean_np)
            pred = infer(model, d_t)[0]
            c_t = c_t.to(pred.device)
            rec = {"run_id": r["run_id"], "scenario_id": sid,
                   "support_set": r.get("support_set"), "dataset": ds, "image_id": image_id,
                   "checkpoint": r["checkpoint"], "checkpoint_sha256": r["checkpoint_sha256"],
                   "checkpoint_step": r.get("checkpoint_step"),
                   "selected_round": r.get("selected_round"),
                   "lq_sha256": lq_sha,
                   "metric_version": ("psnr_rgb_v1|ssim_gauss11x11_s1.5|hybrid_fixed7|lpips_vgg"
                                      if args.lpips else
                                      "psnr_rgb_v1|ssim_gauss11x11_s1.5|hybrid_fixed7"),
                   "psnr_rgb": psnr(pred, c_t), "ssim_rgb": ssim(pred, c_t)}
            if args.lpips:
                rec["lpips_vgg"] = float(lpips_fn()(pred.unsqueeze(0) * 2 - 1,
                                                    c_t.unsqueeze(0) * 2 - 1).item())
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        print(f"[hybrid] {r['run_id']} {r['checkpoint_step']} done", flush=True)
        del model
        torch.cuda.empty_cache()
    out.close()


if __name__ == "__main__":
    main()
