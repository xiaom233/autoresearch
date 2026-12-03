#!/usr/bin/env python3
"""Build the P3 adaptive multi-round trace for DS-1017 (setA).

Round definitions (frozen from the E6-B protocol):
  n=1 R0: 24 training runs.
  n=2 R1: 23 triggered (blind_0008 skipped: LIKELY + support 40.64 >= 35),
         3 changes/trained.
  n=3 R2: 2 triggered (0001, 0020), 1 change/trained (0020); R2 model support
          18.25 < R1 20.07, so the R2 change does not trigger R3 (delta <= 2).
  n=4 R3 / n=5 R4: no triggers under the frozen rule.
Metrics: R0 from P2 E evaluation, R1/support-best from the DS-1017 hybrid pass,
R2 last-model from the P3 R2-0020 evaluation; untrained rounds reuse the last model.
"""
import collections
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
P3 = ROOT / "rebuttal_runs/DS1017_REPAIR/P3_rounds"
E6B = ROOT / "rebuttal_runs/E6B_full24"
SID = [f"blind_{i:04d}" for i in range(1, 25)]
GT_STEPS = {s: len(json.load(open(ROOT / f"exp41/degradation_gt/{s}_params.json"))["pipeline"])
            for s in SID}


def load(pat):
    import glob
    rows = []
    for p in glob.glob(str(pat)):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def table(rows):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[(r["dataset"], r["scenario_id"])][r["run_id"]].append(r)
    out = collections.defaultdict(dict)
    for (ds, sid), runs in by.items():
        allr = [x for v in runs.values() for x in v]
        out[ds][sid] = {"psnr": float(np.mean([x["psnr_rgb"] for x in allr])),
                        "ssim": float(np.mean([x["ssim_rgb"] for x in allr])),
                        "lpips": float(np.mean([x["lpips_vgg"] for x in allr]))}
    return out


def main():
    r0 = table(load(P2 / "metrics/E/*.jsonl"))
    final_rows = []
    for p in (ROOT / "rebuttal_runs/ds1017_lpips/E6B_final").glob("*.jsonl"):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("support_set") == "setA":
                    final_rows.append(r)
    final = table(final_rows)
    r2_0020 = table(load(P3 / "metrics/R2_0020_full.jsonl"))

    # decisions
    r1_dec, r2_dec = {}, {}
    for s in SID:
        p = E6B / "challenges" / f"{s}_setA" / "r1_decision.json"
        if p.exists():
            r1_dec[s] = json.load(open(p))
        p = E6B / "challenges" / f"{s}_setA" / "r2_decision.json"
        if p.exists():
            r2_dec[s] = json.load(open(p))
    r1_changed = {s for s, d in r1_dec.items() if d.get("decision") == "CHANGE"}
    r2_changed = {s for s, d in r2_dec.items() if d.get("decision") == "CHANGE"}
    flow = {
        1: {"opportunities": 24, "triggered": 24, "changed": 0, "trained": 24},
        2: {"opportunities": 24, "triggered": len(r1_dec), "changed": len(r1_changed),
            "trained": len(r1_changed)},
        3: {"opportunities": 24, "triggered": len(r2_dec), "changed": len(r2_changed),
            "trained": len(r2_changed)},
        4: {"opportunities": 24, "triggered": 0, "changed": 0, "trained": 0},
        5: {"opportunities": 24, "triggered": 0, "changed": 0, "trained": 0},
    }

    # per-scenario last-model round: 1 R0, 2 final, 3 R2 for 0020, 4/5 same as 3
    last_round = {}
    for s in SID:
        if s == "blind_0020":
            last_round[s] = 3
        elif s in r1_changed:
            last_round[s] = 2
        else:
            last_round[s] = 1
    support_best = {}
    for s in SID:
        support_best[s] = 2 if s in r1_changed else 1  # R2 never improves support

    trace = []
    for s in SID:
        rec = {"scenario_id": s, "gt_steps": GT_STEPS[s],
               "r1_decision": r1_dec.get(s, {}).get("decision", "NOT_TRIGGERED"),
               "r2_decision": r2_dec.get(s, {}).get("decision", "NOT_TRIGGERED"),
               "last_model_round": last_round[s], "support_best_round": support_best[s],
               "rounds": {}}
        for n in (1, 2, 3, 4, 5):
            if n == 1:
                rec["rounds"][n] = r0
            elif n == 2:
                rec["rounds"][n] = final
            elif n == 3:
                rec["rounds"][n] = r2_0020 if s == "blind_0020" else final
            else:
                rec["rounds"][n] = rec["rounds"][3]
        trace.append(rec)

    # summaries: last model and support-best at each round
    def agg(rows_for_scenario, ds, metric):
        vals = [rows_for_scenario[ds][s][metric] for s in SID]
        return float(np.mean(vals))

    with open(P3 / "rounds_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "round", "dataset", "psnr", "ssim", "lpips",
                    "opportunities", "triggered", "changed", "trained"])
        for kind in ("last_model", "support_best"):
            for n in (1, 2, 3, 4, 5):
                for ds in ("DIV2K", "LSDIR"):
                    tabs = []
                    for rec in trace:
                        if kind == "last_model":
                            tabs.append(rec["rounds"][n])
                        else:
                            # support-best up to round n: cannot use a later round
                            tabs.append(rec["rounds"][min(n, rec["support_best_round"])])
                    vals = {m: float(np.mean([t[ds][s][m] for t, s in zip(tabs, SID)]))
                            for m in ("psnr", "ssim", "lpips")}
                    w.writerow([kind, n, ds, f"{vals['psnr']:.4f}", f"{vals['ssim']:.4f}",
                                f"{vals['lpips']:.4f}", flow[n]["opportunities"],
                                flow[n]["triggered"], flow[n]["changed"], flow[n]["trained"]])
    with open(P3 / "round_trace.jsonl", "w", encoding="utf-8") as f:
        for rec in trace:
            out = {k: v for k, v in rec.items() if k != "rounds"}
            out["round_metrics"] = {n: {ds: rec["rounds"][n][ds][rec["scenario_id"]]
                                        for ds in ("DIV2K", "LSDIR")}
                                    for n in rec["rounds"]}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    lines = ["# P3 DS-1017 adaptive multi-round trace", "",
             "| round | opportunities | triggered | changed | trained |",
             "|---|---:|---:|---:|---:|"]
    for n in (1, 2, 3, 4, 5):
        fl = flow[n]
        lines.append(f"| R{n-1} | {fl['opportunities']} | {fl['triggered']} | {fl['changed']} | {fl['trained']} |")
    lines += ["", "R3/R4 have no triggers: R2-0020 model support 18.25 < R1 20.07 (delta -1.82 <= 2).",
              "Last-model and support-best per-round metrics are in `rounds_summary.csv`; "
              "per-scenario trace in `round_trace.jsonl`."]
    (P3 / "P3_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
