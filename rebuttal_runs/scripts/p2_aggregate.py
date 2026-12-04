#!/usr/bin/env python3
"""Aggregate P2 ablation metrics into tables and paired scene-level bootstrap."""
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
        # average runs and images equally per image
        allr = [x for v in runs.values() for x in v]
        out[ds][sid] = {
            "psnr": float(np.mean([x["psnr_rgb"] for x in allr])),
            "ssim": float(np.mean([x["ssim_rgb"] for x in allr])),
            "lpips": float(np.mean([x["lpips_vgg"] for x in allr])),
        }
    return out


def main():
    a = scen_table(load_rows("metrics/A/*.jsonl"))
    b = scen_table(load_rows("metrics/B/*.jsonl"))
    c = scen_table(load_rows("metrics/C/*.jsonl"))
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
    # D = E for default scenarios, D_new for non-default
    d = collections.defaultdict(dict)
    for ds in ("DIV2K", "LSDIR"):
        for sid in SID:
            d[ds][sid] = d_new[ds][sid] if sid in NON_DEFAULT else e[ds][sid]

    cells = {"A_random": a, "B_qwen": b, "C_dc_star": c, "D_dc": d,
             "E_dc_rs": e, "F_full": f}

    def macro(tab, ds, metric, deg=None):
        vals = [tab[ds][sid][metric] for sid in SID
                if (deg is None or GT_STEPS[sid] == deg) and sid in tab[ds]]
        return float(np.mean(vals))

    # per-cell summary CSV
    with open(P2 / "P2_summary.csv", "w", newline="") as fh:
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

    # per-scenario long CSV
    with open(P2 / "P2_scenarios.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "dataset", "scenario", "gt_steps", "psnr", "ssim", "lpips"])
        for name, tab in cells.items():
            for ds in ("DIV2K", "LSDIR"):
                for sid in SID:
                    r = tab[ds].get(sid)
                    if r:
                        w.writerow([name, ds, sid, GT_STEPS[sid],
                                    f"{r['psnr']:.4f}", f"{r['ssim']:.4f}", f"{r['lpips']:.4f}"])

    # paired scene bootstrap
    rng = np.random.default_rng(20261203)
    comps = [("A_random", "B_qwen", "Qwen DC (B-A)"),
             ("A_random", "C_dc_star", "coarse DC* (C-A)"),
             ("C_dc_star", "D_dc", "fine DC - coarse DC* (D-C)"),
             ("A_random", "D_dc", "DC (D-A)"),
             ("D_dc", "E_dc_rs", "RS/strategy (E-D)"),
             ("E_dc_rs", "F_full", "reflection (F-E)"),
             ("A_random", "F_full", "full pipeline (F-A)"),
             ("D_dc", "F_full", "Strategy+reflection over DC (F-D)")]
    with open(P2 / "P2_differences.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison", "dataset", "metric", "mean_delta", "median_delta",
                    "sd", "ci95_low", "ci95_high", "wins", "n"])
        for c1, c2, label in comps:
            for ds in ("DIV2K", "LSDIR"):
                for metric in ("psnr", "ssim", "lpips"):
                    # treatment (c2) minus control (c1)
                    dvals = np.array([cells[c2][ds][s][metric] - cells[c1][ds][s][metric]
                                      for s in SID])
                    boots = [float(np.mean(dvals[rng.integers(0, len(dvals), len(dvals))]))
                             for _ in range(10000)]
                    w.writerow([label, ds, metric, f"{dvals.mean():+.4f}",
                                f"{np.median(dvals):+.4f}", f"{dvals.std(ddof=1):.4f}",
                                f"{np.percentile(boots, 2.5):+.4f}",
                                f"{np.percentile(boots, 97.5):+.4f}",
                                int((dvals > 0).sum()), len(dvals)])

    # markdown table
    lines = ["# P2 DS-1017 six-cell ablation", "",
             "A Random / B Qwen / C DC* / D DC / E DC+RS / F Full loop",
             "", "| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |", "|---|---|---|"]
    labels = {"A_random": "A Random", "B_qwen": "B Qwen",
              "C_dc_star": "C DC* (coarse categories)",
              "D_dc": "D DC (plain Swin)",
              "E_dc_rs": "E DC+RS (strategy)", "F_full": "F Full loop (adaptive R0/R1)"}
    for name, label in labels.items():
        tab = cells[name]
        lines.append(f"| {label} | {macro(tab,'DIV2K','psnr'):.3f}/{macro(tab,'DIV2K','ssim'):.4f}/{macro(tab,'DIV2K','lpips'):.4f} "
                     f"| {macro(tab,'LSDIR','psnr'):.3f}/{macro(tab,'LSDIR','ssim'):.4f}/{macro(tab,'LSDIR','lpips'):.4f} |")
    lines += [""]
    lines += ["Paired scene-level bootstrap (10k) is in `P2_differences.csv`. "
              "A-F use the same plain Swin+SG training protocol, E6-B setA support "
              "validation/checkpoint selection and hybrid fixed-LQ + LPIPS test. "
              "B reuses the exp40 Qwen+Direct+Swin weights (same Qwen DC, same architecture/"
              "hyperparameters; setA support re-selection); its DC input follows the original "
              "Qwen protocol on exp41 challenge supports. C uses new DS-1017 agent runs "
              "restricted to the simplified skill's representative-function pool on the same "
              "setA supports (coarse major categories, no sub-types). D-C therefore isolates "
              "the perception-pool granularity (coarse vs fine DC), with B-C comparisons also "
              "reflecting the different DC-input support."]
    (P2 / "P2_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
