#!/usr/bin/env python3
"""Evaluate the frozen Exp2 matrix (3 tasks x 3 archs x 3 seeds) on fixed LQ.

Per-image PSNR RGB, SSIM (11x11 Gaussian sigma 1.5) and VGG-LPIPS are
computed with the same implementations used elsewhere in the rebuttal.
Checkpoints: last step (15092). Test LQ: exp2/test_lq, shared across runs.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXP2 = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/exp2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))

import eval_checkpoint as ec  # noqa: E402

TASKS = ["T1_contrast_jpeg", "T2_motion_jpeg", "T3_jpeg_only"]
ARCHS = ["A0_swin_sg", "A1_swin_sg_gcm", "A2_ocab_sg"]
SEEDS = [42, 43, 44]
EXPECTED_PARAMS = {"A0_swin_sg": 421763, "A1_swin_sg_gcm": 447491, "A2_ocab_sg": 466923}


def parse_meta(tag):
    log = EXP2 / "logs" / f"{tag}.log"
    txt = log.read_text(errors="ignore")
    m = re.search(r"EXP_META: (\{.*?\}) ===", txt)
    if not m:
        raise RuntimeError(f"EXP_META missing in {log}")
    return json.loads(m.group(1))


def last_ckpt(tag):
    m = re.match(r"(T\d_[a-z_]+)_(A\d_[a-z_]+)_seed(\d+)$", tag)
    if not m:
        raise ValueError(tag)
    rundir = f"{m.group(2)}_seed{m.group(3)}"
    pat = str(EXP2 / "experiments" / m.group(1) / rundir / "checkpoints" / "*.pt")
    files = glob.glob(pat)
    if not files:
        raise FileNotFoundError(pat)

    def step(p):
        m = re.search(r"step(\d+)\.pt$", p)
        return int(m.group(1)) if m else -1

    return max(files, key=step)


def infer_full(model, img_t):
    ws = model.window_size
    x, h, w = ec.pad_to_window(img_t.unsqueeze(0).to(ec.DEVICE), ws)
    with ec.AMP:
        y = model(x)
    return y[:, :, :h, :w].float().clamp(0, 1)


def run_one(tag):
    m = re.match(r"(T\d_[a-z_]+)_(A\d_[a-z_]+)_seed(\d+)$", tag)
    if not m:
        raise ValueError(tag)
    task, arch, seed = m.group(1), m.group(2), int(m.group(3))
    meta = parse_meta(tag)
    mm = meta["model"]
    model = ec.build_model(meta)
    num_params = sum(p.numel() for p in model.parameters())
    if num_params != EXPECTED_PARAMS[arch]:
        raise RuntimeError(f"{tag}: params {num_params} != {EXPECTED_PARAMS[arch]}")
    ckpath = last_ckpt(tag)
    ck = torch.load(ckpath, map_location=ec.DEVICE, weights_only=True)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    step = int(re.search(r"step(\d+)\.pt$", ckpath).group(1))

    manifest = json.load(open(EXP2 / "manifests/test_lq_manifest.json"))
    pairs = manifest["tasks"][task]["pairs"]
    outdir = EXP2 / "test_metrics"
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{tag}.jsonl"
    if out_path.exists() and len(out_path.read_text().splitlines()) == len(pairs):
        print(f"[skip] {tag} complete", flush=True)
        return
    lpips = ec.lpips_fn()
    t0 = time.time()
    with open(out_path, "w") as f:
        for i, p in enumerate(pairs):
            lq = ec.load_rgb(ROOT / p["lq"])
            hq = ec.load_rgb(ROOT / p["hq"])
            with torch.no_grad():
                pred = infer_full(model, ec.to_tensor(lq))
                tgt = ec.to_tensor(hq).unsqueeze(0).to(ec.DEVICE)
                ps = ec.psnr(pred.squeeze(0), tgt.squeeze(0))
                ss = ec.ssim(pred.squeeze(0), tgt.squeeze(0))
                lp = float(lpips(pred * 2 - 1, tgt * 2 - 1).item())
            del pred, tgt
            f.write(json.dumps({
                "tag": tag, "task": task, "arch": arch, "seed": seed,
                "dataset": p["dataset"], "image_id": p["image_id"],
                "psnr_rgb": ps, "ssim": ss, "lpips": lp,
                "lq_sha256": p["lq_sha256"], "hq_sha256": p["hq_sha256"],
                "lq_path": p["lq"], "hq_path": p["hq"],
                "checkpoint": str(Path(ckpath).relative_to(ROOT)), "step": step,
            }) + "\n")
            if (i + 1) % 50 == 0:
                print(f"[{tag}] {i+1}/{len(pairs)} {time.time()-t0:.0f}s", flush=True)
    print(f"[done] {tag}: {len(pairs)} images in {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-id", type=int, default=None)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--runs", nargs="*", default=None)
    args = ap.parse_args()
    if args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    runs = args.runs or [f"{t}_{a}_seed{s}" for t in TASKS for a in ARCHS for s in SEEDS]
    if args.gpu_id is not None:
        runs = [r for i, r in enumerate(runs) if i % args.num_gpus == args.gpu_id]
    for tag in runs:
        run_one(tag)


if __name__ == "__main__":
    main()
