#!/usr/bin/env python3
"""Build the corrected-D0 plain-Swin table: blind_0020 uses its R1 corrected DC.

D0 was trained on the DS-1017 E6-B setA R0 DC for all 24 scenarios. For
blind_0020 the R0 DC misidentified glass/stretch, making the D0 entry (13.44)
unrepresentative. This script substitutes the RSfix_0020_swin run (same P2
protocol, R1 DC = blur_glass:3 + contrast_weaken_stretch:4) into D0 and
regenerates summary/differences/scenarios/table; the original files are kept.
It also writes the blind_0020 corrected-DC comparison matrix (plain Swin,
Swin+SG, ColorPre from F, plus the GCM-NaN note).
"""
import collections
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
SID = [f"blind_{i:04d}" for i in range(1, 25)]
GT_STEPS = {s: len(json.load(open(ROOT / f"exp41/degradation_gt/{s}_params.json"))["pipeline"])
            for s in SID}
TARGET = "blind_0020"


def load_scen(path):
    tab = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        tab[(r["cell"], r["dataset"], r["scenario"])] = {
            "psnr": float(r["psnr"]), "ssim": float(r["ssim"]), "lpips": float(r["lpips"]),
        }
    return tab


def load_rsfix():
    out = {}
    for name in ("swin", "swinsg"):
        by = collections.defaultdict(list)
        for line in open(P2 / f"metrics/RSfix/RSfix_0020_{name}.jsonl"):
            if line.strip():
                r = json.loads(line)
                by[r["dataset"]].append(r)
        out[name] = {ds: {
            "psnr": float(np.mean([x["psnr_rgb"] for x in v])),
            "ssim": float(np.mean([x["ssim_rgb"] for x in v])),
            "lpips": float(np.mean([x["lpips_vgg"] for x in v])),
        } for ds, v in by.items()}
    return out


def main():
    orig = load_scen(P2 / "P2_swin_scenarios.csv")
    rs = load_rsfix()
    cells = ["A0_random_swin", "B0_qwen_swin", "C0_dc_star_swin", "D0_corrected0020",
             "D_sg", "E_dc_rs", "F_full"]
    tab = collections.defaultdict(dict)
    for c in ("A0_random_swin", "B0_qwen_swin", "C0_dc_star_swin", "D_sg", "E_dc_rs", "F_full"):
        for ds in ("DIV2K", "LSDIR"):
            for s in SID:
                tab[(c, ds, s)] = orig[(c, ds, s)]
    for ds in ("DIV2K", "LSDIR"):
        for s in SID:
            if s == TARGET:
                tab[("D0_corrected0020", ds, s)] = rs["swin"][ds]
            else:
                tab[("D0_corrected0020", ds, s)] = orig[("D0_swin", ds, s)]

    def macro(c, ds, metric, deg=None):
        vals = [tab[(c, ds, s)][metric] for s in SID if deg is None or GT_STEPS[s] == deg]
        return float(np.mean(vals))

    with open(P2 / "P2_swin_corrected0020_scenarios.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "dataset", "scenario", "gt_steps", "psnr", "ssim", "lpips"])
        for c in cells:
            for ds in ("DIV2K", "LSDIR"):
                for s in SID:
                    r = tab[(c, ds, s)]
                    w.writerow([c, ds, s, GT_STEPS[s],
                                f"{r['psnr']:.4f}", f"{r['ssim']:.4f}", f"{r['lpips']:.4f}"])

    with open(P2 / "P2_swin_corrected0020_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        hdr = ["cell", "dataset", "overall_psnr", "overall_ssim", "overall_lpips"]
        for g in (1, 2, 3):
            hdr += [f"deg{g}_psnr", f"deg{g}_ssim", f"deg{g}_lpips"]
        w.writerow(hdr)
        for c in cells:
            for ds in ("DIV2K", "LSDIR"):
                row = [c, ds]
                for m in ("psnr", "ssim", "lpips"):
                    row.append(f"{macro(c, ds, m):.4f}")
                for g in (1, 2, 3):
                    for m in ("psnr", "ssim", "lpips"):
                        row.append(f"{macro(c, ds, m, g):.4f}")
                w.writerow(row)

    rng = np.random.default_rng(20261208)
    comps = [("A0_random_swin", "B0_qwen_swin", "Qwen DC (B0-A0)"),
             ("A0_random_swin", "C0_dc_star_swin", "coarse DC* (C0-A0)"),
             ("C0_dc_star_swin", "D0_corrected0020", "fine DC - coarse DC* (D0c-C0)"),
             ("A0_random_swin", "D0_corrected0020", "DC (D0c-A0)"),
             ("D0_corrected0020", "D_sg", "SimpleGate (D-D0c)"),
             ("D0_corrected0020", "E_dc_rs", "RS full (E-D0c)"),
             ("E_dc_rs", "F_full", "reflection (F-E)"),
             ("D0_corrected0020", "F_full", "full pipeline (F-D0c)"),
             ("A0_random_swin", "F_full", "full pipeline (F-A0)")]
    with open(P2 / "P2_swin_corrected0020_differences.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison", "dataset", "metric", "mean_delta", "median_delta",
                    "sd", "ci95_low", "ci95_high", "wins", "n"])
        for c1, c2, label in comps:
            for ds in ("DIV2K", "LSDIR"):
                for metric in ("psnr", "ssim", "lpips"):
                    d = np.array([tab[(c2, ds, s)][metric] - tab[(c1, ds, s)][metric]
                                  for s in SID])
                    boots = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(10000)]
                    w.writerow([label, ds, metric, f"{d.mean():+.4f}", f"{np.median(d):+.4f}",
                                f"{d.std(ddof=1):.4f}", f"{np.percentile(boots, 2.5):+.4f}",
                                f"{np.percentile(boots, 97.5):+.4f}",
                                int((d > 0).sum()), len(d)])

    # blind_0020 corrected-DC matrix
    F = {(ds, s): None for ds in ("DIV2K", "LSDIR") for s in SID}
    with open(P2 / "P2_rsfix0020_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "dc", "div2k_psnr", "div2k_ssim", "div2k_lpips",
                    "lsdir_psnr", "lsdir_ssim", "lsdir_lpips", "note"])
        rows = [
            ("D0 (R0 DC, plain Swin)", "R0 E6-B setA", orig[("D0_swin", "DIV2K", TARGET)],
             orig[("D0_swin", "LSDIR", TARGET)], "original D0 entry"),
            ("E (R0 DC, RS ColorPre+SG)", "R0 E6-B setA", orig[("E_dc_rs", "DIV2K", TARGET)],
             orig[("E_dc_rs", "LSDIR", TARGET)], "as-implemented RS"),
            ("RSfix swin (R1 DC)", "R1 corrected DC", rs["swin"]["DIV2K"], rs["swin"]["LSDIR"],
             "D0 replacement"),
            ("RSfix swinsg (R1 DC)", "R1 corrected DC", rs["swinsg"]["DIV2K"], rs["swinsg"]["LSDIR"],
             "GCM NaN fallback"),
            ("F (ColorPre+SG, R1 DC)", "R1 corrected DC", orig[("F_full", "DIV2K", TARGET)],
             orig[("F_full", "LSDIR", TARGET)], "F selected R1 run"),
        ]
        for name, dc, d, l, note in rows:
            w.writerow([name, dc, f"{d['psnr']:.4f}", f"{d['ssim']:.4f}", f"{d['lpips']:.4f}",
                        f"{l['psnr']:.4f}", f"{l['ssim']:.4f}", f"{l['lpips']:.4f}", note])
        w.writerow(["GCM (lr5e-4 / grad-clip1)", "R1 corrected DC", "NaN", "NaN", "NaN",
                    "NaN", "NaN", "NaN", "loss nan at step 5079 / 4580; not trainable"])

    lines = ["# P2 plain-Swin ablation with corrected D0 (blind_0020 -> R1 DC)", "",
             "D0 is R0-DC plain Swin for 23 scenarios; blind_0020 uses RSfix_0020_swin "
             "(R1 corrected DC: blur_glass:3 + contrast_weaken_stretch:4). Original files kept.",
             "", "| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |", "|---|---|---|"]
    labels = {"A0_random_swin": "A0 Random + Swin", "B0_qwen_swin": "B0 Qwen + Swin",
              "C0_dc_star_swin": "C0 DC* + Swin",
              "D0_corrected0020": "D0 DC + Swin (0020 R1 DC)",
              "D_sg": "D DC + Swin+SG", "E_dc_rs": "E DC + RS", "F_full": "F Full"}
    for c, label in labels.items():
        lines.append(f"| {label} | {macro(c,'DIV2K','psnr'):.3f}/{macro(c,'DIV2K','ssim'):.4f}/{macro(c,'DIV2K','lpips'):.4f} "
                     f"| {macro(c,'LSDIR','psnr'):.3f}/{macro(c,'LSDIR','ssim'):.4f}/{macro(c,'LSDIR','lpips'):.4f} |")
    lines += ["", "blind_0020 (DIV2K/LSDIR PSNR): R0-DC plain Swin 13.441/12.964; "
              "R0-DC ColorPre 12.687/11.609; R1-DC plain Swin 16.632/15.949; "
              "R1-DC Swin+SG 16.955/16.295; R1-DC ColorPre+SG (F) 18.183/17.496; "
              "GCM NaN (lr5e-4 @5079, grad-clip1 @4580)."]
    (P2 / "P2_swin_corrected0020_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
