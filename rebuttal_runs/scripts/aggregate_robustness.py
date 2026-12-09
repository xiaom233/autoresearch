#!/usr/bin/env python3
"""Aggregate the DS-1017 robustness batches into three-run summaries.

E6-A: rep1/rep2 (existing fixed-LQ final) + rep3 (new).
E6-B: setA/setB (existing fixed-LQ final) + setC (new).
All runs use the same deterministic fixed-LQ test protocol (DIV2K 100 +
LSDIR 250); metrics are PSNR RGB and SSIM (no LPIPS, matching E6-A/B).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROB = ROOT / "rebuttal_runs/DS1017_ROBUSTNESS"
E6A = ROOT / "rebuttal_runs/E6A_full24"
E6B = ROOT / "rebuttal_runs/E6B_full24"
SCENARIOS = [f"blind_{i:04d}" for i in range(1, 25)]


def load_jsonl(paths):
    rows = []
    for p in paths:
        if p.exists():
            rows.extend(json.loads(l) for l in open(p))
    return rows


def e6a_tag(r):
    for rep in ("rep1", "rep2", "rep3"):
        if rep in r["run_id"]:
            return rep
    return None


def e6b_tag(r):
    for s in ("setA", "setB", "setC"):
        if r.get("support_set") == s or s in r["run_id"]:
            return s
    return None


def summarize(rows, tag_fn, tags):
    per = defaultdict(lambda: defaultdict(list))
    lq_by = defaultdict(set)
    for r in rows:
        tag = tag_fn(r)
        if tag not in tags:
            continue
        per[(r["scenario_id"], tag)][r["dataset"]].append(r["psnr_rgb"])
        lq_by[(r["scenario_id"], tag)].add(r["lq_sha256"])
    out = {"per_scenario": {}, "macro": {}}
    for tag in tags:
        vals = {"DIV2K": [], "LSDIR": []}
        for sid in SCENARIOS:
            d = per.get((sid, tag))
            if not d:
                out["per_scenario"].setdefault(sid, {})[tag] = None
                continue
            means = {ds: float(np.mean(v)) for ds, v in d.items()}
            out["per_scenario"].setdefault(sid, {})[tag] = means
            for ds in vals:
                if ds in means:
                    vals[ds].append(means[ds])
        out["macro"][tag] = {
            "DIV2K": float(np.mean(vals["DIV2K"])) if vals["DIV2K"] else None,
            "LSDIR": float(np.mean(vals["LSDIR"])) if vals["LSDIR"] else None,
            "n_DIV2K": len(vals["DIV2K"]), "n_LSDIR": len(vals["LSDIR"]),
        }
    # within-scenario stats across tags
    for ds in ("DIV2K", "LSDIR"):
        sds, gaps = [], []
        for sid in SCENARIOS:
            xs = [out["per_scenario"].get(sid, {}).get(t, {}) for t in tags]
            xs = [x[ds] for x in xs if isinstance(x, dict) and ds in x]
            if len(xs) == len(tags):
                sds.append(float(np.std(xs, ddof=1)))
                gaps.append(float(max(xs) - min(xs)))
        out.setdefault("within", {})[ds] = {
            "n_scenarios": len(sds),
            "mean_within_sd": float(np.mean(sds)) if sds else None,
            "median_gap": float(np.median(gaps)) if gaps else None,
            "max_gap": float(np.max(gaps)) if gaps else None,
        }
    # duplicate LQ sanity
    bad = [k for k, v in lq_by.items() if len(v) > 1]
    out["lq_hash_inconsistent_runs"] = [f"{s}_{t}" for s, t in bad]
    return out


def main():
    e6a_rows = load_jsonl(sorted(E6A.glob("test_metrics_final_gpu*.jsonl")))
    e6a_rows += load_jsonl(sorted(ROB.glob("test_metrics_rep3_gpu*.jsonl")))
    e6b_rows = load_jsonl(sorted(E6B.glob("test_metrics_final_gpu*.jsonl")))
    e6b_rows += load_jsonl(sorted(ROB.glob("test_metrics_setC_gpu*.jsonl")))

    res = {"E6A": summarize(e6a_rows, e6a_tag, ["rep1", "rep2", "rep3"]),
           "E6B": summarize(e6b_rows, e6b_tag, ["setA", "setB", "setC"])}
    (ROB / "robustness_summary.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# DS-1017 robustness follow-up", "",
          "Fixed-LQ protocol (DIV2K valid 100 + LSDIR val 250; PSNR RGB / SSIM; "
          "support-selected final checkpoint per run).", ""]
    for name, tags in (("E6-A fixed support set", ["rep1", "rep2", "rep3"]),
                       ("E6-B support-set sampling", ["setA", "setB", "setC"])):
        key = "E6A" if name.startswith("E6-A") else "E6B"
        r = res[key]
        md.append(f"## {name}")
        md.append("")
        md.append("| Group | DIV2K PSNR | LSDIR PSNR |")
        md.append("|---|---|---|")
        for t in tags:
            m = r["macro"][t]
            md.append(f"| {t} | {m['DIV2K']:.3f} ({m['n_DIV2K']}) | "
                      f"{m['LSDIR']:.3f} ({m['n_LSDIR']}) |")
        w = r["within"]
        md.append("")
        md.append(f"Within-scenario SD (dB): DIV2K {w['DIV2K']['mean_within_sd']:.3f} "
                  f"(n={w['DIV2K']['n_scenarios']}), LSDIR "
                  f"{w['LSDIR']['mean_within_sd']:.3f} (n={w['LSDIR']['n_scenarios']}); "
                  f"median/max gap DIV2K {w['DIV2K']['median_gap']:.3f}/"
                  f"{w['DIV2K']['max_gap']:.3f}, LSDIR {w['LSDIR']['median_gap']:.3f}/"
                  f"{w['LSDIR']['max_gap']:.3f}.")
        if r["lq_hash_inconsistent_runs"]:
            md.append("")
            md.append("LQ hash inconsistency: " + ", ".join(r["lq_hash_inconsistent_runs"]))
        md.append("")
        md.append("| Scenario | " + " | ".join(tags) + " | DIV2K gap | LSDIR gap |")
        md.append("|---|" + "---|" * len(tags) + "---|---|")
        for sid in SCENARIOS:
            ps = r["per_scenario"].get(sid, {})
            row = [sid]
            div, ls = [], []
            for t in tags:
                x = ps.get(t)
                if x is None:
                    row.append("NA")
                else:
                    row.append(f"{x.get('DIV2K', float('nan')):.2f} / "
                               f"{x.get('LSDIR', float('nan')):.2f}")
                    if "DIV2K" in x:
                        div.append(x["DIV2K"])
                    if "LSDIR" in x:
                        ls.append(x["LSDIR"])
            gd = f"{max(div)-min(div):.2f}" if len(div) == len(tags) else "NA"
            gl = f"{max(ls)-min(ls):.2f}" if len(ls) == len(tags) else "NA"
            row += [gd, gl]
            md.append("| " + " | ".join(row) + " |")
        md.append("")
    md.append("Note: blind_0018_setC is excluded because its GCM R0 training "
              "diverged (NaN loss) and R1 was NO_CHANGE; the three-set E6-B "
              "statistics use the 23 scenarios with all sets.")
    (ROB / "robustness_summary.md").write_text("\n".join(md), encoding="utf-8")
    for key in ("E6A", "E6B"):
        print(key, json.dumps(res[key]["macro"], ensure_ascii=False))
        print("  within", json.dumps(res[key]["within"], ensure_ascii=False))


if __name__ == "__main__":
    main()
