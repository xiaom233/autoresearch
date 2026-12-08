#!/usr/bin/env python3
"""Aggregate the plain-Swin (no SimpleGate) P2 ablation.

Cells:
  A0/B0/C0/D0: plain Swin fixed backbone (no SG) with Random/Qwen/DC*/DC.
  D: DC + Swin+SG (SG-only control; same DC as D0).
  E: DC+RS (strategy; mostly Swin+SG plus 3 scenario-specific configs).
  F: Full loop (E + CLR).
SG is credited to the RS configuration space, not to the fixed backbone.
"""
import collections
import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
SID = [f"blind_{i:04d}" for i in range(1, 25)]
GT_STEPS = {s: len(json.load(open(ROOT / f"exp41/degradation_gt/{s}_params.json"))["pipeline"])
            for s in SID}
NON_DEFAULT = {"blind_0012", "blind_0018", "blind_0020"}


def load_rows(pat):
    rows = []
    for p in glob.glob(str(P2 / pat)):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def scen_table(rows):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[(r["dataset"], r["scenario_id"])][r["run_id"]].append(r)
    out = collections.defaultdict(dict)
    for (ds, sid), runs in by.items():
        allr = [x for v in runs.values() for x in v]
        out[ds][sid] = {
            "psnr": float(np.mean([x["psnr_rgb"] for x in allr])),
            "ssim": float(np.mean([x["ssim_rgb"] for x in allr])),
            "lpips": float(np.mean([x["lpips_vgg"] for x in allr])),
        }
    return out


def main():
    a0 = scen_table(load_rows("metrics/A0/*.jsonl"))
    b0 = scen_table(load_rows("metrics/B0/*.jsonl"))
    c0 = scen_table(load_rows("metrics/C0/*.jsonl"))
    d0 = scen_table(load_rows("metrics/D0/*.jsonl"))
    e = scen_table(load_rows("metrics/E/*.jsonl"))
    d_new = scen_table(load_rows("metrics/D_new/*.jsonl"))
    f_rows = []
    for p in (ROOT / "rebuttal_runs/ds1017_lpips/E6B_final").glob("*.jsonl"):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("support_set") == "setA":
                    f_rows.append(r)
    f = scen_table(f_rows)
    d = collections.defaultdict(dict)
    for ds in ("DIV2K", "LSDIR"):
        for sid in SID:
            d[ds][sid] = d_new[ds][sid] if sid in NON_DEFAULT else e[ds][sid]

    cells = {"A0_random_swin": a0, "B0_qwen_swin": b0, "C0_dc_star_swin": c0,
             "D0_swin": d0, "D_sg": d, "E_dc_rs": e, "F_full": f}

    def macro(tab, ds, metric, deg=None):
        vals = [tab[ds][sid][metric] for sid in SID
                if (deg is None or GT_STEPS[sid] == deg) and sid in tab[ds]]
        return float(np.mean(vals))

    with open(P2 / "P2_swin_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        hdr = ["cell", "dataset", "overall_psnr", "overall_ssim", "overall_lpips"]
        for g in (1, 2, 3):
            hdr += [f"deg{g}_psnr", f"deg{g}_ssim", f"deg{g}_lpips"]
        w.writerow(hdr)
        for name, tab in cells.items():
            for ds in ("DIV2K", "LSDIR"):
                row = [name, ds]
                for metric in ("psnr", "ssim", "lpips"):
                    row.append(f"{macro(tab, ds, metric):.4f}")
                for g in (1, 2, 3):
                    for metric in ("psnr", "ssim", "lpips"):
                        row.append(f"{macro(tab, ds, metric, g):.4f}")
                w.writerow(row)

    with open(P2 / "P2_swin_scenarios.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "dataset", "scenario", "gt_steps", "psnr", "ssim", "lpips"])
        for name, tab in cells.items():
            for ds in ("DIV2K", "LSDIR"):
                for sid in SID:
                    r = tab[ds].get(sid)
                    if r:
                        w.writerow([name, ds, sid, GT_STEPS[sid],
                                    f"{r['psnr']:.4f}", f"{r['ssim']:.4f}", f"{r['lpips']:.4f}"])

    rng = np.random.default_rng(20261207)
    comps = [("A0_random_swin", "B0_qwen_swin", "Qwen DC (B0-A0)"),
             ("A0_random_swin", "C0_dc_star_swin", "coarse DC* (C0-A0)"),
             ("C0_dc_star_swin", "D0_swin", "fine DC - coarse DC* (D0-C0)"),
             ("A0_random_swin", "D0_swin", "DC (D0-A0)"),
             ("D0_swin", "D_sg", "SimpleGate (D-D0)"),
             ("D0_swin", "E_dc_rs", "RS full (E-D0, SG + scenario-specific)"),
             ("D_sg", "E_dc_rs", "RS beyond Swin+SG (E-D)"),
             ("E_dc_rs", "F_full", "reflection (F-E)"),
             ("D0_swin", "F_full", "full pipeline (F-D0)"),
             ("A0_random_swin", "F_full", "full pipeline (F-A0)")]
    with open(P2 / "P2_swin_differences.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison", "dataset", "metric", "mean_delta", "median_delta",
                    "sd", "ci95_low", "ci95_high", "wins", "n"])
        for c1, c2, label in comps:
            for ds in ("DIV2K", "LSDIR"):
                for metric in ("psnr", "ssim", "lpips"):
                    dvals = np.array([cells[c2][ds][s][metric] - cells[c1][ds][s][metric]
                                      for s in SID])
                    boots = [float(np.mean(dvals[rng.integers(0, len(dvals), len(dvals))]))
                             for _ in range(10000)]
                    w.writerow([label, ds, metric, f"{dvals.mean():+.4f}",
                                f"{np.median(dvals):+.4f}", f"{dvals.std(ddof=1):.4f}",
                                f"{np.percentile(boots, 2.5):+.4f}",
                                f"{np.percentile(boots, 97.5):+.4f}",
                                int((dvals > 0).sum()), len(dvals)])

    lines = ["# P2 plain-Swin ablation (SG credited to RS)", "",
             "Fixed backbone is plain Swin (no SimpleGate). D adds SG only; E adds the "
             "RS strategy (mostly Swin+SG plus scenario-specific configs); F adds CLR.",
             "", "| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |", "|---|---|---|"]
    labels = {"A0_random_swin": "A0 Random + Swin",
              "B0_qwen_swin": "B0 Qwen + Swin",
              "C0_dc_star_swin": "C0 DC* + Swin",
              "D0_swin": "D0 DC + Swin",
              "D_sg": "D DC + Swin+SG",
              "E_dc_rs": "E DC + RS",
              "F_full": "F Full loop"}
    for name, label in labels.items():
        tab = cells[name]
        lines.append(f"| {label} | {macro(tab,'DIV2K','psnr'):.3f}/{macro(tab,'DIV2K','ssim'):.4f}/{macro(tab,'DIV2K','lpips'):.4f} "
                     f"| {macro(tab,'LSDIR','psnr'):.3f}/{macro(tab,'LSDIR','ssim'):.4f}/{macro(tab,'LSDIR','lpips'):.4f} |")
    lines += ["", "Paired scene-level bootstrap (10k) is in `P2_swin_differences.csv`. "
              "All fixed-backbone cells use the same DS-1017 DC sources and the P2 protocol; "
              "D0 vs D isolates SimpleGate, E vs D0 is the full RS effect, E vs D is the "
              "scenario-specific part beyond the Swin+SG default. D0's blind_0020 entry uses "
              "its R1 corrected DC (blur_glass:3 + contrast_weaken_stretch:4; "
              "RSfix_0020_swin) because the R0 DC misidentified glass/stretch; the other 23 "
              "scenarios use the R0 DC (original D0 files kept as *_originalR0DC.*)."]
    (P2 / "P2_swin_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
