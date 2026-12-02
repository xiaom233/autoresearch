#!/usr/bin/env python3
"""Score restored SIDD PNGs against clean pairs (dfpir env: torch+lpips).

Reads <restored-dir>/clean_<idx>.png produced by sidd_extra_restore.py, finds
the matching clean file in the given pair dirs, and writes rows in the same
JSONL schema used by the E4 SIDD baselines.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))
from eval_paired import psnr, ssim, lpips_fn  # noqa: E402


def to_tensor(p):
    a = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(a).permute(2, 0, 1).float().div(255.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--restored-dir", required=True)
    ap.add_argument("--clean-dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--controller", required=True)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--num-gpus", type=int, default=1)
    args = ap.parse_args()

    clean = {}
    for d in args.clean_dirs:
        for p in Path(d).glob("clean_*.png"):
            clean[p.stem] = p
    files = sorted(Path(args.restored_dir).glob("clean_*.png"))
    files = [p for i, p in enumerate(files) if i % args.num_gpus == args.gpu_id]
    lp = lpips_fn().cuda()
    out = open(args.out, "a")
    done = 0
    for p in files:
        if p.stem not in clean:
            continue
        pred = to_tensor(p).cuda()
        target = to_tensor(clean[p.stem]).cuda()
        rec = {"controller": args.controller, "scenario": "sidd-full1280",
               "dataset": "E4", "image_id": p.stem,
               "psnr_rgb": psnr(pred, target), "ssim_rgb": ssim(pred, target),
               "lpips_vgg": float(lp(pred.unsqueeze(0) * 2 - 1,
                                     target.unsqueeze(0) * 2 - 1).item())}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        done += 1
        if done % 50 == 0:
            print(f"[score] GPU{args.gpu_id}: {done}/{len(files)}", flush=True)
    out.close()
    print(f"[score] GPU{args.gpu_id} done: {done} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
