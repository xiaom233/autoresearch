#!/usr/bin/env python3
"""Aggregate P1 official DFPIR (CLIP prompt) results and verify test LQ hashes."""
import collections
import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "rebuttal_runs/DS1017_REPAIR/P1_DFPIR_official"
SID = [f"blind_{i:04d}" for i in range(1, 25)]
GT_STEPS = {s: len(json.load(open(ROOT / f"exp41/degradation_gt/{s}_params.json"))["pipeline"])
            for s in SID}


def main():
    rows = []
    for p in glob.glob(str(P1 / "metrics/dfpir_shard*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    key = lambda r: (r["scenario_id"], r["dataset"], r["image_id"])
    ded = {}
    dup = 0
    for r in rows:
        if key(r) in ded:
            dup += 1
        ded[key(r)] = r
    rs = list(ded.values())
    missing = [(s, ds) for s in SID for ds in ("DIV2K", "LSDIR")
               if sum(1 for r in rs if r["scenario_id"] == s and r["dataset"] == ds)
               != (100 if ds == "DIV2K" else 250)]

    # canonical test LQ hashes from the DS-1017 hybrid pass (E6B final)
    canon = {}
    for p in (ROOT / "rebuttal_runs/ds1017_lpips/E6B_final").glob("*.jsonl"):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("support_set") == "setA":
                    canon[(r["scenario_id"], r["dataset"], r["image_id"])] = r["lq_sha256"]
    hash_bad = [k for k, r in ded.items() if k in canon and r["lq_sha256"] != canon[k]]
    hash_unknown = [k for k in ded if k not in canon]

    # per scenario/dataset means
    by = collections.defaultdict(list)
    for r in rs:
        by[(r["scenario_id"], r["dataset"])].append(r)
    scen = {}
    for (s, ds), v in by.items():
        scen[(s, ds)] = {
            "psnr": float(np.mean([x["psnr_rgb"] for x in v])),
            "ssim": float(np.mean([x["ssim_rgb"] for x in v])),
            "lpips": float(np.mean([x["lpips_vgg"] for x in v])),
            "prompt": v[0]["prompt_key"], "n": len(v),
        }

    def macro(ds, metric, deg=None, prompt=None):
        vals = [scen[(s, ds)][metric] for s in SID
                if (deg is None or GT_STEPS[s] == deg)
                and (prompt is None or scen[(s, ds)]["prompt"] == prompt)]
        return float(np.mean(vals)) if vals else None

    with open(P1 / "P1_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "group", "psnr", "ssim", "lpips", "n_scenarios"])
        for ds in ("DIV2K", "LSDIR"):
            for label, kw in ([("overall", {}), ("deg1", {"deg": 1}), ("deg2", {"deg": 2}),
                               ("deg3", {"deg": 3}), ("prompt_denoise25", {"prompt": "denoise25"}),
                               ("prompt_deblur", {"prompt": "deblur_motion"}),
                               ("prompt_lowlight", {"prompt": "lowlight"})]):
                vals = [scen[(s, ds)] for s in SID
                        if ("deg" not in kw or GT_STEPS[s] == kw["deg"])
                        and ("prompt" not in kw or scen[(s, ds)]["prompt"] == kw["prompt"])]
                w.writerow([ds, label,
                            f"{np.mean([v['psnr'] for v in vals]):.4f}",
                            f"{np.mean([v['ssim'] for v in vals]):.4f}",
                            f"{np.mean([v['lpips'] for v in vals]):.4f}", len(vals)])
    with open(P1 / "P1_scenarios.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "dataset", "gt_steps", "prompt", "psnr", "ssim", "lpips", "n"])
        for s in SID:
            for ds in ("DIV2K", "LSDIR"):
                r = scen[(s, ds)]
                w.writerow([s, ds, GT_STEPS[s], r["prompt"], f"{r['psnr']:.4f}",
                            f"{r['ssim']:.4f}", f"{r['lpips']:.4f}", r["n"]])
    lines = ["# P1 official DFPIR 5D with official CLIP prompts", "",
             f"rows={len(rs)} duplicates={dup} missing_cells={len(missing)} "
             f"lq_hash_mismatch={len(hash_bad)} lq_unknown={len(hash_unknown)}", "",
             "| Dataset | Overall PSNR/SSIM/LPIPS | deg1 | deg2 | deg3 |",
             "|---|---|---|---|---|"]
    for ds in ("DIV2K", "LSDIR"):
        lines.append(f"| {ds} | {macro(ds,'psnr'):.3f}/{macro(ds,'ssim'):.4f}/{macro(ds,'lpips'):.4f} "
                     f"| {macro(ds,'psnr',1):.3f} | {macro(ds,'psnr',2):.3f} | {macro(ds,'psnr',3):.3f} |")
    lines += ["", "Prompt mapping: GT task label (oracle task label), official CLIP encoder; "
              "14 denoise-sigma25 / 8 motion-deblur / 2 lowlight. Mixed/compression-only fallbacks disclosed.",
              "Official checkpoint sha `db0b4130...`; same hybrid fixed-LQ test as DS-1017."]
    (P1 / "P1_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if dup or missing or hash_bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
