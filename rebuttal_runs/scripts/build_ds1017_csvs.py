#!/usr/bin/env python3
"""Build the DS-1017 (new Skill agent) versions of the benchmark_results CSVs.

Old exp40/exp41 rows (DeepSeek-V4-preview chain) are preserved as-is; DS-1017
columns/rows are appended. Originals are backed up once as
*.pre_ds1017.csv and the script is idempotent (safe to rerun after the LPIPS
re-evaluation finishes).

Data sources:
  E6A_full24: R0-only (selection.jsonl) and final (selection_final.jsonl)
  E6B_full24: final, setA/setB support variants
  E6C_support_size: final, size1/size3 support-size variants (size5 = E6B setA)
  ds1017_lpips/<set>: hybrid fixed-LQ re-evaluation with VGG-LPIPS (preferred)
"""
import csv
import glob
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BR = ROOT / "benchmark_results"
SID = [f"blind_{i:04d}" for i in range(1, 25)]
GT_STEPS = {s: len(json.load(open(ROOT / f"exp41/degradation_gt/{s}_params.json"))["pipeline"])
            for s in SID}
E6A = ROOT / "rebuttal_runs/E6A_full24"
E6B = ROOT / "rebuttal_runs/E6B_full24"
E6C = ROOT / "rebuttal_runs/E6C_support_size"
LP = ROOT / "rebuttal_runs/ds1017_lpips"

# name, dir tag, lpips set, lpips filter, fallback glob, fallback filter, description
VARIANTS = [
    ("DS1017-R0", "ds1017_r0", "E6A_R0", None,
     str(E6A / "test_metrics_gpu*.jsonl"), None,
     "E6-A R0-only (24 scenarios x rep1+rep2, Swin+SG Direct, support-selected ckpt)"),
    ("DS1017-final", "ds1017_final", "E6A_final", None,
     str(E6A / "test_metrics_final_gpu*.jsonl"), None,
     "E6-A final (R0/R1 selected by support PSNR; rep1+rep2)"),
    ("DS1017-setA", "ds1017_setA", "E6B_final", "setA",
     str(E6B / "test_metrics_final_gpu*.jsonl"), "setA",
     "E6-B support-set A (5 random DIV2K_train supports; full LLM flow)"),
    ("DS1017-setB", "ds1017_setB", "E6B_final", "setB",
     str(E6B / "test_metrics_final_gpu*.jsonl"), "setB",
     "E6-B support-set B (independent 5 random DIV2K_train supports)"),
    ("DS1017-size1", "ds1017_size1", "E6C_final", "size1",
     str(E6C / "test_metrics_final_gpu*.jsonl"), "size1",
     "E6-C support size k=1 (nested subset of setA)"),
    ("DS1017-size3", "ds1017_size3", "E6C_final", "size3",
     str(E6C / "test_metrics_final_gpu*.jsonl"), "size3",
     "E6-C support size k=3 (nested subset of setA)"),
    ("DS1017-size5", "ds1017_size5", "E6B_final", "setA",
     str(E6B / "test_metrics_final_gpu*.jsonl"), "setA",
     "E6-C support size k=5 (= E6-B setA)"),
]


def load_rows(pat, filt=None):
    rows = []
    for p in glob.glob(pat):
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if filt is not None and r.get("support_set") != filt:
                continue
            rows.append(r)
    return rows


def lpips_rows(set_name, filt=None):
    rows = []
    for p in glob.glob(str(LP / set_name / "*.jsonl")):
        for line in open(p):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    # dedupe by (run_id, dataset, image_id)
    ded = {}
    for r in rows:
        if filt is not None and r.get("support_set") != filt:
            continue
        ded[(r["run_id"], r["dataset"], r["image_id"])] = r
    return list(ded.values())


def variant_rows(name, lp_set, lp_filt, fb_pat, fb_filt):
    raw = lpips_rows(lp_set, None)
    have_lpips = (len(raw) == 16800 and all("lpips_vgg" in r for r in raw))
    if have_lpips:
        rows = [r for r in raw if lp_filt is None or r.get("support_set") == lp_filt]
    else:
        rows = load_rows(fb_pat, fb_filt)
    for r in rows:
        if "lpips_vgg" not in r:
            r["lpips_vgg"] = None
    return rows, have_lpips


def scenario_table(rows):
    """(dataset, scenario) -> mean psnr/ssim/lpips and unique-image count."""
    by = {}
    for r in rows:
        key = (r["dataset"], r["scenario_id"])
        by.setdefault(key, []).append(r)
    out = {}
    for (ds, sid), rs in by.items():
        def mean(k):
            vals = [x[k] for x in rs if x.get(k) is not None]
            return float(np.mean(vals)) if vals else None
        out[(ds, sid)] = {
            "psnr": mean("psnr_rgb"), "ssim": mean("ssim_rgb"),
            "lpips": mean("lpips_vgg"),
            "n": len({x["image_id"] for x in rs}),
        }
    return out


def fnum(x, nd):
    return "" if x is None else f"{x:.{nd}f}"


def backup(path):
    bp = path.with_name(path.stem + ".pre_ds1017" + path.suffix)
    if not bp.exists():
        shutil.copy2(path, bp)
    return bp


def pipe_pred(p):
    if p is None:
        return None
    if isinstance(p, dict):
        p = p.get("pipeline", p)
    return [(x["function"], int(x["severity"])) if isinstance(x, dict)
            else (x[0], int(x[1])) for x in p]


def pipe_str(p):
    return " | ".join(f"{f}({sev})" for f, sev in p) if p else ""


def pred_file(exp_dir, name, rnd=""):
    path = exp_dir / "challenges" / name / f"predicted_params{rnd}.json"
    return pipe_pred(json.load(open(path))) if path.exists() else None


def final_map(exp_dir):
    out = {}
    for line in open(exp_dir / "selection_final.jsonl"):
        r = json.loads(line)
        out[r["run_id"]] = pipe_pred(r["predicted_pipeline"])
    return out


def score_pipe(gtp, pred):
    if pred is None:
        return 0, 0
    t = sp = 0
    for i, (f, sev) in enumerate(gtp):
        if i < len(pred) and pred[i][0] == f:
            t += 1
            if pred[i][1] == sev:
                sp += 1
    return t, sp


def acc_agg(items):
    tt = ss = dd = 0
    for g, p in items:
        t, sp = score_pipe(g, p)
        tt += t
        ss += sp
        dd += len(g)
    return 100.0 * tt / dd, 100.0 * ss / dd


def main():
    all_scen = {}
    have = {}
    var_rows = {}
    for name, tag, lp_set, lp_filt, fb_pat, fb_filt, desc in VARIANTS:
        rows, ok = variant_rows(name, lp_set, lp_filt, fb_pat, fb_filt)
        have[name] = ok
        var_rows[name] = rows
        tab = scenario_table(rows)
        all_scen[name] = tab
        # per-challenge benchmark CSV (mirrors the old exp40_best layout)
        outdir = BR / tag
        outdir.mkdir(parents=True, exist_ok=True)
        for ds in ("DIV2K", "LSDIR"):
            with open(outdir / f"{ds}_benchmark.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["method", "dataset", "challenge", "psnr", "ssim", "lpips", "count"])
                for s in SID:
                    r = tab.get((ds, s))
                    if r is None:
                        continue
                    w.writerow([tag, ds, s, fnum(r["psnr"], 2), fnum(r["ssim"], 4),
                                fnum(r["lpips"], 4), r["n"]])
        print(f"{name}: rows={len(rows)} lpips={'yes' if ok else 'no'}")

    # long per-scenario CSV
    with open(BR / "ds1017_scenarios.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "dataset", "challenge", "gt_steps", "psnr", "ssim", "lpips", "n_images"])
        for name, *_ in VARIANTS:
            for ds in ("DIV2K", "LSDIR"):
                for s in SID:
                    r = all_scen[name].get((ds, s))
                    if r is None:
                        continue
                    w.writerow([name, ds, s, GT_STEPS[s], fnum(r["psnr"], 4),
                                fnum(r["ssim"], 4), fnum(r["lpips"], 4), r["n"]])

    # summary (overall + 1/2/3-deg)
    def macro(tab, ds, group=None):
        vals = []
        for s in SID:
            if group is not None and GT_STEPS[s] != group:
                continue
            r = tab.get((ds, s))
            if r is not None:
                vals.append(r["psnr"])
        return float(np.mean(vals)) if vals else None

    def macro_ssim(tab, ds, group=None):
        vals = []
        for s in SID:
            if group is not None and GT_STEPS[s] != group:
                continue
            r = tab.get((ds, s))
            if r is not None:
                vals.append(r["ssim"])
        return float(np.mean(vals)) if vals else None

    def macro_lp(tab, ds, group=None):
        vals = []
        for s in SID:
            if group is not None and GT_STEPS[s] != group:
                continue
            r = tab.get((ds, s))
            if r is not None and r["lpips"] is not None:
                vals.append(r["lpips"])
        return float(np.mean(vals)) if vals else None

    with open(BR / "ds1017_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["variant", "dataset", "overall_psnr", "overall_ssim", "overall_lpips"]
        for g in (1, 2, 3):
            hdr += [f"deg{g}_psnr", f"deg{g}_ssim", f"deg{g}_lpips"]
        hdr += ["n_scenarios", "lpips_available"]
        w.writerow(hdr)
        for name, *_ in VARIANTS:
            tab = all_scen[name]
            for ds in ("DIV2K", "LSDIR"):
                row = [name, ds, fnum(macro(tab, ds), 4), fnum(macro_ssim(tab, ds), 4),
                       fnum(macro_lp(tab, ds), 4)]
                for g in (1, 2, 3):
                    row += [fnum(macro(tab, ds, g), 4), fnum(macro_ssim(tab, ds, g), 4),
                            fnum(macro_lp(tab, ds, g), 4)]
                row += [len([s for s in SID if (ds, s) in tab]),
                        "yes" if have[name] else "no"]
                w.writerow(row)

    # per-variant degradation-composition breakdown (deg_breakdown/ layout)
    degdir = BR / "deg_breakdown"
    degdir.mkdir(parents=True, exist_ok=True)
    for name, *_ in VARIANTS:
        rows = []
        for ds in ("DIV2K", "LSDIR"):
            for metric, key in (("PSNR", "psnr"), ("SSIM", "ssim"), ("LPIPS", "lpips")):
                vals = []
                for g in (1, 2, 3):
                    vv = []
                    for s in SID:
                        if GT_STEPS[s] != g:
                            continue
                        r = all_scen[name].get((ds, s))
                        if r is not None and r[key] is not None:
                            vv.append(r[key])
                    vals.append(float(np.mean(vv)) if vv else None)
                nd = 2 if metric == "PSNR" else 4
                rows.append([ds if metric == "PSNR" else "", metric] + [fnum(v, nd) for v in vals])
        with open(degdir / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "Metric", "1-deg", "2-deg", "3-deg"])
            w.writerows(rows)

    # rounds / support-hyperparameter comparison
    with open(BR / "ds1017_rounds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["configuration", "DIV2K_PSNR", "DIV2K_SSIM", "DIV2K_LPIPS",
                    "LSDIR_PSNR", "LSDIR_SSIM", "LSDIR_LPIPS", "description"])
        for name, _, _, _, _, _, desc in VARIANTS:
            tab = all_scen[name]
            w.writerow([name, fnum(macro(tab, "DIV2K"), 4), fnum(macro_ssim(tab, "DIV2K"), 4),
                        fnum(macro_lp(tab, "DIV2K"), 4),
                        fnum(macro(tab, "LSDIR"), 4), fnum(macro_ssim(tab, "LSDIR"), 4),
                        fnum(macro_lp(tab, "LSDIR"), 4), desc])
        # per-rep rows for the two E6-A configurations
        for base in ("DS1017-R0", "DS1017-final"):
            for rep in (1, 2):
                sub = [r for r in var_rows[base] if f"_rep{rep}" in r.get("run_id", "")]
                tab = scenario_table(sub)
                w.writerow([f"{base}-rep{rep}",
                            fnum(macro(tab, "DIV2K"), 4), fnum(macro_ssim(tab, "DIV2K"), 4),
                            fnum(macro_lp(tab, "DIV2K"), 4),
                            fnum(macro(tab, "LSDIR"), 4), fnum(macro_ssim(tab, "LSDIR"), 4),
                            fnum(macro_lp(tab, "LSDIR"), 4),
                            f"{base} single agent run (n=24 scenarios)"])

    # round flow / hyperparameter summary (from E6 summaries)
    e6a = json.load(open(E6A / "e6a_full24_summary.json"))
    e6b = json.load(open(E6B / "e6b_full24_newonly_summary.json"))
    e6c = json.load(open(E6C / "e6c_summary.json"))
    rf = e6a["round_flow"]
    flow = [
        ("model", "deepseek-flash (DS-1017 new Skill agents)"),
        ("E6-A scenarios", "24 (exp41 blind_0001-0024)"),
        ("E6-A runs", "48 = 24 scenarios x 2 independent agent reps"),
        ("E6-A R1 triggered", f"{rf['r1_triggered']}/48"),
        ("E6-A R1 decision files", str(rf["r1_decision_files"])),
        ("E6-A R1 pipeline changes", str(rf["r1_change"])),
        ("E6-A R1 trained", str(rf["r1_trained"])),
        ("E6-A R1 support delta mean/median",
         f"{rf['r1_support_delta_mean']:.2f} / {rf['r1_support_delta_median']:.2f} dB"),
        ("E6-A R2 triggered", str(rf["r2_triggered"])),
        ("E6-A R2 trained", str(rf["r2_trained"])),
        ("E6-A selected rounds", f"R0 {rf['selected_round_counts']['R0']} / R1 {rf['selected_round_counts']['R1']}"),
        ("E6-B selected rounds",
         "; ".join(f"{k}={v}" for k, v in e6b.get("selected_rounds", {}).items())),
    ]
    for ds in ("DIV2K", "LSDIR"):
        p = e6c["paired"][ds]
        for key, label in [("size3_minus_size1", "size3 - size1"),
                           ("size5_minus_size3", "size5 - size3"),
                           ("size5_minus_size1", "size5 - size1")]:
            v = p[key]
            flow.append((f"E6-C {ds} {label}",
                         f"{v['mean']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] "
                         f"wins {v['wins']}/{v['n']}"))
    flow.append(("LPIPS status", "hybrid fixed-LQ VGG-LPIPS; " +
                 ("complete" if all(have.values()) else "pending re-eval for some variants")))
    with open(BR / "ds1017_round_flow.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "value"])
        w.writerows(flow)

    # ---- degradation.csv: append DS-1017 variant columns ----
    deg_path = BR / "degradation.csv"
    deg_bak = backup(deg_path)
    rows = list(csv.reader(open(deg_bak)))
    # rows: 0 comment, 1 group header, 2 method header, 3 deg labels, 4.. data
    deg_variants = [v for v in VARIANTS if v[0] != "DS1017-size5"]
    n_add = 3 * len(deg_variants)
    old_groups = (len(rows[2]) - 2) // 3  # 6 old method groups
    def pad(row, n):
        return row + [""] * (n - len(row))
    rows = [pad(r, 20) for r in rows]
    rows[1] += ["DS-1017 (2026-12)"] + [""] * (n_add - 1)
    for i, (name, *_rest) in enumerate(deg_variants):
        rows[2] += [name, "", ""]
    # rebuild the label row: the old file had an off-by-one shift and numeric labels
    rows[3] = ["", ""] + ["1-deg", "2-deg", "3-deg"] * (old_groups + len(deg_variants))
    def degval(tab, ds, metric, g):
        vals = []
        for s in SID:
            if GT_STEPS[s] != g:
                continue
            r = tab.get((ds, s))
            if r is None:
                continue
            key = {"PSNR": "psnr", "SSIM": "ssim", "LPIPS": "lpips"}[metric]
            v = r[key]
            if v is not None:
                vals.append(v)
        return float(np.mean(vals)) if vals else None
    current_ds = None
    for row in rows[4:]:
        if row[0] in ("DIV2K", "LSDIR"):
            current_ds = row[0]
        ds = current_ds
        metric = row[1]
        for name, *_ in deg_variants:
            tab = all_scen[name]
            for g in (1, 2, 3):
                v = degval(tab, ds, metric, g)
                nd = 2 if metric == "PSNR" else 4
                row.append(fnum(v, nd))
    if not all(have.values()):
        rows.append(["# DS-1017 LPIPS pending: hybrid fixed-LQ VGG-LPIPS re-eval in progress; "
                     "rerun build_ds1017_csvs.py after completion."])
    with open(deg_path, "w", newline="") as f:
        r0 = rows[0]
        f.write(",".join(r0) + "\n")
        f.write("# DS-1017 columns appended 2026-12-02 (E6-A/E6-B/E6-C, deepseek-flash/DS-1017); "
                "old columns are the exp40 DeepSeek-V4-preview chain.\n")
        csv.writer(f).writerows(rows[1:])

    # ---- ablation.csv: append DS-1017 rows ----
    abl_path = BR / "ablation.csv"
    abl_bak = backup(abl_path)
    rows = list(csv.reader(open(abl_bak)))
    rows.append(["# DS-1017 rows (2026-12-02): E6-A/B/C new Skill agents; "
                 "old rows are the exp40 DeepSeek-V4-preview chain."])
    for name, *_ in VARIANTS:
        tab = all_scen[name]
        row = [name,
               fnum(macro(tab, "DIV2K"), 4), fnum(macro_ssim(tab, "DIV2K"), 4),
               fnum(macro_lp(tab, "DIV2K"), 4),
               fnum(macro(tab, "LSDIR"), 4), fnum(macro_ssim(tab, "LSDIR"), 4),
               fnum(macro_lp(tab, "LSDIR"), 4)]
        rows.append(row)
    if not all(have.values()):
        rows.append(["# DS-1017 LPIPS pending: hybrid fixed-LQ VGG-LPIPS re-eval in progress; "
                     "rerun build_ds1017_csvs.py after completion."])
    with open(abl_path, "w", newline="") as f:
        # keep original comments; add DS-1017 note before the appended rows
        csv.writer(f).writerows(rows)

    # ---- blind ID accuracy + detail (DS-1017) ----
    gt = {s: pipe_pred(json.load(open(ROOT / f"exp41/degradation_gt/{s}_params.json")))
          for s in SID}
    fA, fB, fC = final_map(E6A), final_map(E6B), final_map(E6C)
    preds = {}
    for rep in (1, 2):
        preds[f"E6A_R0_rep{rep}"] = {s: pred_file(E6A, f"{s}_rep{rep}") for s in SID}
        preds[f"E6A_R1_rep{rep}"] = {s: pred_file(E6A, f"{s}_rep{rep}", "_R1") for s in SID}
        preds[f"E6A_final_rep{rep}"] = {s: fA.get(f"E6A24_{s}_rep{rep}") for s in SID}
    for st in ("setA", "setB"):
        preds[f"E6B_{st}_R0"] = {s: pred_file(E6B, f"{s}_{st}") for s in SID}
        preds[f"E6B_{st}_final"] = {s: fB.get(f"E6B_{s}_{st}") for s in SID}
    for sz in ("size1", "size3"):
        preds[f"E6C_{sz}_R0"] = {s: pred_file(E6C, f"{s}_{sz}") for s in SID}
        preds[f"E6C_{sz}_final"] = {s: fC.get(f"E6C_{s}_{sz}") for s in SID}
    preds["E6C_size5_R0"] = preds["E6B_setA_R0"]
    preds["E6C_size5_final"] = preds["E6B_setA_final"]

    acc_rows = []
    for k, d in preds.items():
        t, sp = acc_agg([(gt[s], d[s]) for s in SID])
        acc_rows.append((f"DS-1017 {k}", t, sp))
    for kind in ("R0", "final"):
        ts = [acc_agg([(gt[s], preds[f"E6A_{kind}_rep{r}"][s]) for s in SID]) for r in (1, 2)]
        acc_rows.append((f"DS-1017 E6-A {kind} mean(rep1,rep2)",
                         float(np.mean([x[0] for x in ts])),
                         float(np.mean([x[1] for x in ts]))))
    oracle = []
    for rep in (1, 2):
        tt = ss = 0
        for s in SID:
            t0, s0 = score_pipe(gt[s], preds[f"E6A_R0_rep{rep}"][s])
            t1, s1 = score_pipe(gt[s], preds[f"E6A_R1_rep{rep}"][s])
            tt += max(t0, t1)
            ss += max(s0, s1)
        oracle.append((100 * tt / 48, 100 * ss / 48))
        acc_rows.append((f"DS-1017 E6-A oracle R0/R1 rep{rep}", oracle[-1][0], oracle[-1][1]))
    acc_rows.append(("DS-1017 E6-A oracle R0/R1 mean",
                     float(np.mean([x[0] for x in oracle])),
                     float(np.mean([x[1] for x in oracle]))))

    acc_path = BR / "blind_id_accuracy.csv"
    acc_bak = backup(acc_path)
    acc = list(csv.reader(open(acc_bak)))
    acc.append(["# DS-1017 (2026-12-02): E6-A/B/C new Skill agents (deepseek-flash/DS-1017); "
                "Type/Spec same index-based definition; old Ours = exp40 DeepSeek-V4-preview chain."])
    for label, t, s in acc_rows:
        acc.append([label, f"{t:.1f}", f"{s:.1f}"])
    with open(acc_path, "w", newline="") as f:
        csv.writer(f).writerows(acc)

    with open(BR / "blind_id_detail_ds1017.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "challenge", "gt_steps", "gt_pipeline", "pred_pipeline",
                    "type_match", "spec_match", "type_score", "spec_score"])
        for k, d in preds.items():
            for s in SID:
                t, sp = score_pipe(gt[s], d[s])
                w.writerow([k, s, GT_STEPS[s], pipe_str(gt[s]), pipe_str(d[s]),
                            t, sp, f"{t}/{GT_STEPS[s]}", f"{sp}/{GT_STEPS[s]}"])

    print("wrote degradation/ablation/ds1017_* CSVs and blind ID CSVs")


if __name__ == "__main__":
    main()
