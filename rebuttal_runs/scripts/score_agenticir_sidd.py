#!/usr/bin/env python3
"""Score the adapted AgenticIR SIDD run (JPEG-CAR -> denoising, SR excluded).

Restored blocks live in datasets/E4/sidd/agenticir_sidd/dn/degraded_<i>.png;
GT blocks in datasets/E4/sidd/verify/clean_<i>.png. Writes per-image metrics
and a summary with scene-level paired bootstrap vs M_blind.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))
from eval_paired import psnr, ssim, lpips_fn  # noqa: E402

V = ROOT / "datasets/E4/sidd/verify"
OUT = ROOT / "rebuttal_runs/E4/sidd/agenticir_sidd"


def t(p):
    return torch.from_numpy(np.array(Image.open(p).convert("RGB"), dtype=np.uint8)) \
        .permute(2, 0, 1).float().div(255.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--restored-dir", default=str(ROOT / "datasets/E4/sidd/agenticir_sidd/dn"))
    args = ap.parse_args()
    rest = Path(args.restored_dir)
    lf = lpips_fn().cuda()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1280):
        pred = t(rest / f"degraded_{i}.png").cuda()
        gt = t(V / f"clean_{i}.png").cuda()
        rows.append({
            "controller": "AgenticIR", "scenario": "sidd-full1280", "dataset": "E4",
            "image_id": f"clean_{i}", "psnr_rgb": psnr(pred, gt), "ssim_rgb": ssim(pred, gt),
            "lpips_vgg": float(lf(pred.unsqueeze(0) * 2 - 1, gt.unsqueeze(0) * 2 - 1).item()),
        })
    with open(OUT / "agenticir_metrics.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    def mean(rs, key):
        return float(np.mean([r[key] for r in rs]))

    test = [r for r in rows if int(r["image_id"].split("_")[1]) < 1120]
    bal = [r for r in rows if int(r["image_id"].split("_")[1]) % 32 == 0]
    support = {1120, 1152, 1184, 1216, 1248}
    no_ov = [r for r in rows if int(r["image_id"].split("_")[1]) not in support]
    summ = {
        "full1280": {"n": len(rows), "missing": 0,
                     "psnr": mean(rows, "psnr_rgb"), "ssim": mean(rows, "ssim_rgb"),
                     "lpips": mean(rows, "lpips_vgg")},
        "test1120": {"n": len(test), "psnr": mean(test, "psnr_rgb")},
        "balanced40": {"n": len(bal), "psnr": mean(bal, "psnr_rgb")},
        "no_overlap1275": {"n": len(no_ov), "psnr": mean(no_ov, "psnr_rgb")},
    }

    mb = {}
    for d in (ROOT / "rebuttal_runs/E4/sidd/full_eval",
              ROOT / "rebuttal_runs/E4/sidd/full_eval_1280_extra"):
        for p in d.glob("M_blind_gpu*.jsonl"):
            for line in open(p):
                if line.strip():
                    r = json.loads(line)
                    mb[r["image_id"]] = r
    assert len(mb) == 1280, len(mb)
    dvals = np.array([r["psnr_rgb"] - mb[r["image_id"]]["psnr_rgb"] for r in rows])
    scene = np.array([int(r["image_id"].split("_")[1]) // 32 for r in rows])
    scen_d = np.array([dvals[scene == s].mean() for s in range(40)])
    rng = np.random.default_rng(42)
    boots = [float(np.mean(scen_d[rng.integers(0, 40, 40)])) for _ in range(10000)]
    summ["vs_m_blind"] = {
        "mean_delta": float(dvals.mean()), "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)),
        "wins_scenes": int((scen_d > 0).sum()), "n_scenes": 40,
        "wins_blocks": int((dvals > 0).sum()), "n_blocks": 1280,
    }
    (OUT / "agenticir_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
