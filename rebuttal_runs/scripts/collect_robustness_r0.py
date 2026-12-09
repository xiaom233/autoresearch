#!/usr/bin/env python3
"""Collect R0 results for the DS-1017 robustness batches and plan R1.

E6-A rep3: fixed Direct Swin+SG training; E6-B setC: strategy-driven training.
Trigger follows the existing E6-A collect rule: NaN, UNCERTAIN/POOR verdict,
or LIKELY with support PSNR < 35 dB.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = [f"blind_{i:04d}" for i in range(1, 25)]
BATCHES = {
    "E6A_rep3": {
        "out": ROOT / "rebuttal_runs/E6A_full24",
        "names": [f"{s}_rep3" for s in SCENARIOS],
    },
    "E6B_setC": {
        "out": ROOT / "rebuttal_runs/E6B_full24",
        "names": [f"{s}_setC" for s in SCENARIOS],
    },
}


def parse(name, out):
    log = out / "logs" / f"{name}.log"
    cdir = out / "challenges" / name
    rec = {"name": name, "done": False, "nan": False, "best_step": None,
           "support_psnr": None, "verdict": None, "log": str(log.relative_to(ROOT))}
    if log.exists():
        txt = log.read_text(errors="ignore")
        rec["done"] = "TRAIN END" in txt
        rec["nan"] = ("loss: nan" in txt) or ("PSNR_RGB=nan" in txt)
        m = re.search(r"Loaded best checkpoint: step (\d+) \(Set14 PSNR_RGB=([0-9.]+|nan)\)", txt)
        if m:
            rec["best_step"] = int(m.group(1))
            rec["support_psnr"] = float(m.group(2)) if m.group(2) != "nan" else None
    pp = cdir / "predicted_params.json"
    if pp.exists():
        d = json.loads(pp.read_text())
        rec["verdict"] = str(d.get("analysis", {}).get("verdict", "UNKNOWN")).upper()
        rec["pipeline"] = [[s["function"], int(s["severity"])]
                           for s in d.get("pipeline", [])]
    return rec


def main():
    allplans = {}
    for batch, cfg in BATCHES.items():
        plan = []
        for name in cfg["names"]:
            r = parse(name, cfg["out"])
            if not r["done"]:
                plan.append({**r, "status": "pending", "need_r1": None})
                continue
            if r["nan"]:
                need, why = True, "R0 training NaN"
            elif r["verdict"] in ("UNCERTAIN", "POOR"):
                need, why = True, f"verdict={r['verdict']}"
            elif r["support_psnr"] is not None and r["support_psnr"] < 35:
                need, why = True, f"LIKELY but support PSNR {r['support_psnr']:.2f}<35"
            else:
                need, why = False, f"LIKELY with support PSNR {r['support_psnr']}"
            plan.append({**r, "status": "done", "need_r1": need, "reason": why})
            cdir = cfg["out"] / "challenges" / name
            (cdir / "r0_result.json").write_text(json.dumps(
                {k: r[k] for k in ("name", "done", "nan", "best_step",
                                   "support_psnr", "verdict", "log")},
                indent=2, ensure_ascii=False), encoding="utf-8")
        outfile = ROOT / f"rebuttal_runs/DS1017_ROBUSTNESS/reflection_plan_{batch}.json"
        outfile.parent.mkdir(parents=True, exist_ok=True)
        outfile.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        done = [x for x in plan if x["status"] == "done"]
        need = [x for x in done if x["need_r1"]]
        allplans[batch] = plan
        print(f"{batch}: done {len(done)}/24, R1 needed {len(need)}")
        for x in plan:
            if x["status"] == "done":
                print(f"  {x['name']:18s} {str(x['verdict']):9s} "
                      f"support={x['support_psnr']} need_r1={x['need_r1']} ({x['reason']})")
            else:
                print(f"  {x['name']:18s} pending")
    return allplans


if __name__ == "__main__":
    main()
