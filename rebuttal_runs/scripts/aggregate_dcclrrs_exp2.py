#!/usr/bin/env python3
"""Aggregate the frozen Exp2 matrix: absolute metrics, deltas, interactions.

Reads exp2/test_metrics/*.jsonl (per-image PSNR/SSIM/LPIPS), computes
task x architecture means over seeds, paired image-bootstrap intervals for
module - A0, and the pre-registered interaction contrasts.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP2 = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/exp2"
TASKS = ["T1_contrast_jpeg", "T2_motion_jpeg", "T3_jpeg_only"]
ARCHS = {"A0_swin_sg": "A0", "A1_swin_sg_gcm": "GCM", "A2_ocab_sg": "OCAB"}
SEEDS = [42, 43, 44]
DATASETS = ["DIV2K", "LSDIR"]
B_BOOT = 1000
BOOT_SEED = 20261208


def load_rows():
    rows = []
    for f in sorted((EXP2 / "test_metrics").glob("*.jsonl")):
        rows.extend(json.loads(l) for l in open(f))
    return rows


def main():
    rows = load_rows()
    want = {f"{t}_{a}_seed{s}" for t in TASKS for a in ARCHS for s in SEEDS}
    got = {r["tag"] for r in rows}
    missing = sorted(want - got)
    if missing:
        print("WARNING missing runs:", missing)
    if not rows:
        raise SystemExit("no metrics")

    # per (task, arch, seed, dataset) mean; non-finite metrics mark a failed run
    cell = defaultdict(list)
    per_image = defaultdict(dict)
    failed_runs = defaultdict(list)
    for r in rows:
        key = (r["task"], r["arch"], r["seed"], r["dataset"])
        if not all(math.isfinite(r[k]) for k in ("psnr_rgb", "ssim", "lpips")):
            failed_runs[(r["task"], r["arch"], r["seed"])].append(r["image_id"])
            continue
        cell[key].append((r["psnr_rgb"], r["ssim"], r["lpips"]))
        per_image[key][r["image_id"]] = r
    failed_summary = {f"{t}_{a}_seed{s}": sorted(set(v))
                      for (t, a, s), v in failed_runs.items()}

    summary = {"cells": {}, "per_task": {}, "interactions": {}, "seeds": {},
               "failed_runs": failed_summary}
    for t in TASKS:
        summary["per_task"][t] = {}
        for a in ARCHS:
            summary["per_task"][t][a] = {}
            for ds in DATASETS:
                seed_means, valid_seeds = [], []
                for s in SEEDS:
                    vals = cell.get((t, a, s, ds), [])
                    if vals:
                        arr = np.array(vals)
                        seed_means.append(arr.mean(axis=0))
                        valid_seeds.append(s)
                failed = [s for s in SEEDS if s not in valid_seeds]
                if not seed_means:
                    summary["per_task"][t][a][ds] = {
                        "status": "failed", "n_images": 0,
                        "failed_seeds": failed, "n_valid_seeds": 0,
                        "psnr": None, "ssim": None, "lpips": None,
                        "psnr_seed_values": [], "psnr_seed_sd": None,
                    }
                    continue
                sm = np.array(seed_means)  # valid seeds x 3
                summary["per_task"][t][a][ds] = {
                    "status": "ok" if not failed else "partial",
                    "n_images": len(cell[(t, a, valid_seeds[0], ds)]),
                    "psnr": float(sm[:, 0].mean()),
                    "psnr_seed_values": [float(x) for x in sm[:, 0]],
                    "psnr_seed_sd": float(sm[:, 0].std(ddof=1)) if len(sm) > 1 else None,
                    "ssim": float(sm[:, 1].mean()),
                    "lpips": float(sm[:, 2].mean()),
                    "n_valid_seeds": len(valid_seeds),
                    "valid_seeds": valid_seeds,
                    "failed_seeds": failed,
                }

    # paired deltas vs A0: per image, average seed deltas, bootstrap images
    rng = np.random.default_rng(BOOT_SEED)
    for t in TASKS:
        for a in ["A1_swin_sg_gcm", "A2_ocab_sg"]:
            for ds in DATASETS:
                deltas_by_image = defaultdict(list)
                seed_deltas, delta_seeds = [], []
                for s in SEEDS:
                    base = per_image.get((t, "A0_swin_sg", s, ds), {})
                    mod = per_image.get((t, a, s, ds), {})
                    common = base.keys() & mod.keys()
                    if not common:
                        continue
                    per_img = {img: mod[img]["psnr_rgb"] - base[img]["psnr_rgb"]
                               for img in common}
                    delta_seeds.append(s)
                    seed_deltas.append(float(np.mean(list(per_img.values()))))
                    for img, dv in per_img.items():
                        deltas_by_image[img].append(dv)
                key = f"{t}|{ARCHS[a]}_minus_A0|{ds}"
                if not deltas_by_image:
                    summary["cells"][key] = {
                        "status": "failed", "delta_psnr": None, "ci95": None,
                        "seed_deltas": [], "delta_seeds": [], "n_images": 0}
                    continue
                imgs = sorted(deltas_by_image)
                v = np.array([np.mean(deltas_by_image[i]) for i in imgs])
                bs = np.empty(B_BOOT)
                for b in range(B_BOOT):
                    idx = rng.integers(0, len(v), len(v))
                    bs[b] = v[idx].mean()
                summary["cells"][key] = {
                    "status": "ok" if len(delta_seeds) == len(SEEDS) else "partial",
                    "delta_psnr": float(v.mean()),
                    "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    "p_positive": float((bs > 0).mean()),
                    "seed_deltas": seed_deltas,
                    "delta_seeds": delta_seeds,
                    "n_valid_seeds": len(delta_seeds),
                    "n_images": len(v),
                }

    def d(key):
        c = summary["cells"].get(key)
        return c["delta_psnr"] if c else None

    # pre-registered interactions (per dataset); undefined if a module cell failed
    for ds in DATASETS:
        gcm_c = f"T1_contrast_jpeg|GCM_minus_A0|{ds}"
        gcm_m = f"T2_motion_jpeg|GCM_minus_A0|{ds}"
        oca_m = f"T2_motion_jpeg|OCAB_minus_A0|{ds}"
        oca_c = f"T1_contrast_jpeg|OCAB_minus_A0|{ds}"
        jpg = f"T3_jpeg_only|GCM_minus_A0|{ds}"
        vals = {k: d(k) for k in (gcm_c, gcm_m, oca_m, oca_c)}
        rec = {"status": "ok", "jpeg_GCM_reference": d(jpg),
               "GCM_contrast_n_valid_seeds":
                   summary["cells"].get(gcm_c, {}).get("n_valid_seeds"),
               "GCM_motion_n_valid_seeds":
                   summary["cells"].get(gcm_m, {}).get("n_valid_seeds")}
        if all(v is not None for v in vals.values()):
            rec.update({
                "GCM_contrast_minus_motion": vals[gcm_c] - vals[gcm_m],
                "OCAB_motion_minus_contrast": vals[oca_m] - vals[oca_c],
                "contrast_GCM_minus_OCAB": vals[gcm_c] - vals[oca_c],
                "motion_OCAB_minus_GCM": vals[oca_m] - vals[gcm_m],
                "ranking_reversal_contrast_vs_motion":
                    (vals[gcm_c] > vals[oca_c]) != (vals[gcm_m] > vals[oca_m]),
            })
            if (rec["GCM_contrast_n_valid_seeds"] or 0) < len(SEEDS) or \
                    (rec["GCM_motion_n_valid_seeds"] or 0) < len(SEEDS):
                rec["status"] = "partial_due_to_failed_GCM_runs"
        else:
            rec["status"] = "incomplete_due_to_failed_GCM_run"
            rec["available_deltas"] = vals
        summary["interactions"][ds] = rec

    # oracle per task (test-selected, reference only; failed cells excluded)
    for ds in DATASETS:
        summary.setdefault("oracle", {})[ds] = {}
        for t in TASKS:
            vals = {a: summary["per_task"][t][a][ds]["psnr"]
                    for a in ARCHS if summary["per_task"][t][a][ds]["psnr"] is not None}
            if vals:
                best = max(vals, key=vals.get)
                summary["oracle"][ds][t] = {"best_arch": ARCHS[best], "psnr": vals[best],
                                            "all": {ARCHS[a]: v for a, v in vals.items()}}

    (EXP2 / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding="utf-8")

    # matrix CSV
    lines = ["task,dataset,arch,status,n_valid_seeds,psnr,psnr_seed_sd,ssim,lpips,delta_vs_A0,delta_ci95"]
    for t in TASKS:
        for ds in DATASETS:
            for a in ARCHS:
                c = summary["per_task"][t][a].get(ds)
                if not c or c.get("psnr") is None:
                    lines.append(f"{t},{ds},{ARCHS[a]},failed,0,NA,NA,NA,NA,NA,NA")
                    continue
                if a == "A0_swin_sg":
                    delta, ci = 0.0, "[0,0]"
                else:
                    dk = summary["cells"].get(f"{t}|{ARCHS[a]}_minus_A0|{ds}")
                    delta = dk["delta_psnr"] if dk and dk.get("delta_psnr") is not None else None
                    ci = json.dumps(dk["ci95"]) if delta is not None else "NA"
                def fmt(x):
                    return f"{x:.4f}" if x is not None else "NA"
                lines.append(
                    f"{t},{ds},{ARCHS[a]},{c['status']},{c['n_valid_seeds']},"
                    f"{fmt(c['psnr'])},{fmt(c['psnr_seed_sd'])},{fmt(c['ssim'])},"
                    f"{fmt(c['lpips'])},{fmt(delta)},{ci}")
    (EXP2 / "matrix.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # markdown
    md = ["# Exp2 controlled matrix summary", "",
          "Fixed-LQ test: DIV2K valid 100 + LSDIR val 250 per task; last-step "
          "checkpoints; mean over seeds 42/43/44; paired image bootstrap for deltas.", ""]
    for ds in DATASETS:
        md.append(f"## {ds}")
        md.append("")
        md.append("| Task | A0 PSNR | GCM PSNR (Δ) | OCAB PSNR (Δ) | GCM 95% CI | OCAB 95% CI |")
        md.append("|---|---|---|---|---|---|")
        for t in TASKS:
            cells = summary["per_task"][t]
            a0 = cells["A0_swin_sg"][ds]
            row = [t, f"{a0['psnr']:.3f}"]
            cis = []
            for a in ["A1_swin_sg_gcm", "A2_ocab_sg"]:
                c = cells[a][ds]
                dk = summary["cells"].get(f"{t}|{ARCHS[a]}_minus_A0|{ds}")
                if c.get("psnr") is None:
                    row.append("fail")
                    cis.append("NA")
                elif dk is None or dk.get("delta_psnr") is None:
                    row.append(f"{c['psnr']:.3f} (NA, {c['n_valid_seeds']}/3 seeds)")
                    cis.append("NA")
                else:
                    row.append(f"{c['psnr']:.3f} ({dk['delta_psnr']:+.3f}, "
                               f"{c['n_valid_seeds']}/3 seeds)")
                    cis.append(f"[{dk['ci95'][0]:+.3f}, {dk['ci95'][1]:+.3f}]")
            md.append("| " + " | ".join(row + cis) + " |")
        md.append("")
        failed = summary.get("failed_runs", {})
        if failed:
            md.append("Failed (non-finite checkpoint or inference) runs: " +
                      ", ".join(sorted(failed)) + ". These cells are excluded from "
                      "means and marked `fail`; see the run-level JSON for details.")
            md.append("")
    if "interactions" in summary:
        md.append("## Interactions")
        md.append("")
        for ds, it in summary["interactions"].items():
            md.append(f"- **{ds}**: " + "; ".join(f"{k} = {v:+.3f}" if isinstance(v, float)
                                                  else f"{k} = {v}" for k, v in it.items()))
        md.append("")
    (EXP2 / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"rows {len(rows)}; runs {len(got)}/{len(want)}; wrote summary.json/md/matrix.csv")
    def show(dk):
        if not dk or dk.get("delta_psnr") is None:
            return "FAIL"
        return (f"{dk['delta_psnr']:+.3f} "
                f"[{dk['ci95'][0]:+.3f},{dk['ci95'][1]:+.3f}] "
                f"({dk.get('n_valid_seeds')}/3 seeds)")

    for ds in DATASETS:
        for t in TASKS:
            a0 = summary["per_task"][t]["A0_swin_sg"][ds]["psnr"]
            g = summary["cells"].get(f"{t}|GCM_minus_A0|{ds}")
            o = summary["cells"].get(f"{t}|OCAB_minus_A0|{ds}")
            print(f"{ds} {t}: A0 {a0:.3f}  GCM {show(g)}  OCAB {show(o)}")


if __name__ == "__main__":
    main()
