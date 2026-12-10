#!/usr/bin/env python3
"""Evaluate checkpoints/models on the canonical fixed-LQ set.

Modes:
  autoir --selection S.jsonl   RestoreNet checkpoints from selection rows
  n2n    --ckpt-dir DIR        N2N models: official zero-shot (--zero-shot) or
                               per-scenario {sid}.pth from DIR
Writes per-image PSNR/SSIM/VGG-LPIPS JSONL.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REQ = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS"
FIX = REQ / "fixed_lq"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))
sys.path.insert(0, str(ROOT / "benchmark/Neighbor2Neighbor"))
import eval_checkpoint as ec  # noqa: E402
from arch_unet import UNet  # noqa: E402

SCEN = [f"blind_{i:04d}" for i in range(1, 25)]
DATA = {"DIV2K": ROOT / "datasets/DIV2K/DIV2K_valid_HR",
        "LSDIR": ROOT / "datasets/LSDIR/val1/HR/val"}


def load_manifest():
    m = json.load(open(FIX / "manifest.json"))
    by = {}
    for r in m["rows"]:
        by.setdefault(r["scenario_id"], []).append(r)
    return by


def metrics(pred, tgt, lpips):
    return (ec.psnr(pred.squeeze(0), tgt.squeeze(0)),
            ec.ssim(pred.squeeze(0), tgt.squeeze(0)),
            float(lpips(pred * 2 - 1, tgt * 2 - 1).item()))


def eval_autoir(rows, by, out_path):
    lp = ec.lpips_fn()
    with open(out_path, "w") as f:
        for r in rows:
            sid = r["scenario_id"]
            model = ec.build_model(r["exp_meta"])
            ck = torch.load(ROOT / r["checkpoint"], map_location=ec.DEVICE,
                            weights_only=True)
            model.load_state_dict(ck["model"], strict=True)
            model.eval()
            for row in by[sid]:
                lq = ec.load_rgb(ROOT / row["lq"])
                hq = ec.load_rgb(ROOT / row["clean"])
                with torch.no_grad():
                    x, h, w = ec.pad_to_window(
                        ec.to_tensor(lq).unsqueeze(0).to(ec.DEVICE), model.window_size)
                    with ec.AMP:
                        y = model(x)
                    pred = y[:, :, :h, :w].float().clamp(0, 1)
                    tgt = ec.to_tensor(hq).unsqueeze(0).to(ec.DEVICE)
                    ps, ss, lpv = metrics(pred, tgt, lp)
                f.write(json.dumps({
                    "run": r.get("run_id") or r.get("name") or sid,
                    "scenario_id": sid, "dataset": row["dataset"],
                    "image_id": row["image_id"], "checkpoint": r["checkpoint"],
                    "lq_sha256": row["lq_sha256"], "psnr_rgb": ps,
                    "ssim_rgb": ss, "lpips_vgg": lpv,
                }) + "\n")
            print(f"[autoir] {sid} {r.get('run_id', '')}", flush=True)


def eval_n2n(sids, by, ckpt_dir, zero_shot, out_path):
    official = ROOT / "benchmark/Neighbor2Neighbor/pretrained_model/model_gauss5-50_b4e100r02.pth"
    lp = ec.lpips_fn()
    with open(out_path, "w") as f:
        for sid in sids:
            model = UNet(in_nc=3, out_nc=3, n_feature=48).to(ec.DEVICE)
            path = official if zero_shot else Path(ckpt_dir) / f"{sid}.pth"
            model.load_state_dict(torch.load(path, map_location=ec.DEVICE,
                                             weights_only=True))
            model.eval()
            for row in by[sid]:
                lq = ec.load_rgb(ROOT / row["lq"])
                hq = ec.load_rgb(ROOT / row["clean"])
                x = ec.to_tensor(lq).unsqueeze(0).to(ec.DEVICE)
                _, _, H, W = x.shape
                ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
                if ph or pw:
                    x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
                with torch.no_grad():
                    y = model(x)[:, :, :H, :W].float().clamp(0, 1)
                    tgt = ec.to_tensor(hq).unsqueeze(0).to(ec.DEVICE)
                    ps, ss, lpv = metrics(y, tgt, lp)
                f.write(json.dumps({
                    "run": "N2N_ft" if not zero_shot else "N2N_zero_shot",
                    "scenario_id": sid, "dataset": row["dataset"],
                    "image_id": row["image_id"], "checkpoint": str(path),
                    "lq_sha256": row["lq_sha256"], "psnr_rgb": ps,
                    "ssim_rgb": ss, "lpips_vgg": lpv,
                }) + "\n")
            print(f"[n2n] {sid} {'zero' if zero_shot else 'ft'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["autoir", "n2n"])
    ap.add_argument("--selection")
    ap.add_argument("--ckpt-dir")
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-id", type=int, default=None)
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--scenarios", nargs="*")
    args = ap.parse_args()
    if args.gpu_id is not None:
        torch.cuda.set_device(args.gpu_id)
    by = load_manifest()
    sids = args.scenarios or SCEN
    if args.gpu_id is not None:
        sids = [s for i, s in enumerate(sids) if i % args.num_gpus == args.gpu_id]
    if args.mode == "autoir":
        rows = [json.loads(l) for l in open(args.selection)]
        if args.scenarios:
            rows = [r for r in rows if r["scenario_id"] in sids]
        elif args.gpu_id is not None:
            rows = [r for i, r in enumerate(rows) if i % args.num_gpus == args.gpu_id]
        eval_autoir(rows, by, args.out)
    else:
        eval_n2n(sids, by, args.ckpt_dir, args.zero_shot, args.out)


if __name__ == "__main__":
    main()
