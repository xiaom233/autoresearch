#!/usr/bin/env python3
"""Collect robustness R1 results and plan R2 (CHANGE and support delta > 2 dB)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = [f"blind_{i:04d}" for i in range(1, 25)]
BATCHES = {
    "E6A_rep3": {"out": ROOT / "rebuttal_runs/E6A_full24",
                 "names": [f"{s}_rep3" for s in SCENARIOS]},
    "E6B_setC": {"out": ROOT / "rebuttal_runs/E6B_full24",
                 "names": [f"{s}_setC" for s in SCENARIOS]},
}


def pipe(path):
    if not path.exists():
        return None
    return [[s["function"], int(s["severity"])]
            for s in json.loads(path.read_text())["pipeline"]]


def parse(name, rnd, out):
    log = out / "logs" / (f"{name}.log" if rnd == "R0" else f"{name}_{rnd}.log")
    if not log.exists():
        return None
    txt = log.read_text(errors="ignore")
    if "TRAIN END" not in txt:
        return None
    if "loss: nan" in txt:
        return {"round": rnd, "nan": True, "support_psnr": None}
    m = re.search(r"Loaded best checkpoint: step (\d+) \(Set14 PSNR_RGB=([0-9.]+|nan)\)", txt)
    if not m:
        return None
    return {"round": rnd, "nan": m.group(2) == "nan",
            "best_step": int(m.group(1)),
            "support_psnr": None if m.group(2) == "nan" else float(m.group(2))}


def main():
    for batch, cfg in BATCHES.items():
        plan = []
        for name in cfg["names"]:
            cdir = cfg["out"] / "challenges" / name
            p0 = pipe(cdir / "predicted_params.json")
            p1 = pipe(cdir / "predicted_params_R1.json")
            r0 = parse(name, "R0", cfg["out"])
            r1 = parse(name, "R1", cfg["out"])
            if p1 is None:
                plan.append({"name": name, "status": "no_r1_params"})
                continue
            change = (p0 != p1)
            d = None
            if r0 and r1 and r0.get("support_psnr") is not None and r1.get("support_psnr") is not None:
                d = r1["support_psnr"] - r0["support_psnr"]
            if r1 is None:
                need, why = False, "R1 not trained (no pipeline change or skipped)"
            elif not change:
                need, why = False, "R1 pipeline identical"
            elif d is None:
                need, why = False, "R1 missing support PSNR/NaN"
            elif d > 2.0:
                need, why = True, f"CHANGE and R1 support {d:+.2f} dB > 2"
            else:
                need, why = False, f"CHANGE but R1 support delta {d:+.2f} dB <= 2"
            rec = {"name": name, "status": "done", "change": change,
                   "r0_support_psnr": r0.get("support_psnr") if r0 else None,
                   "r1_support_psnr": r1.get("support_psnr") if r1 else None,
                   "delta": d, "need_r2": need, "reason": why}
            plan.append(rec)
            if r1:
                (cdir / "r1_result.json").write_text(json.dumps(
                    {**r1, "pipeline": p1}, indent=2, ensure_ascii=False), encoding="utf-8")
        path = ROOT / f"rebuttal_runs/DS1017_ROBUSTNESS/r2_plan_{batch}.json"
        path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        need = [x["name"] for x in plan if x.get("need_r2")]
        print(f"{batch}: R2 needed {len(need)}: {need}")
        for x in plan:
            if x.get("change"):
                print(f"  {x['name']:18s} r0={x.get('r0_support_psnr')} "
                      f"r1={x.get('r1_support_psnr')} delta={x.get('delta')} "
                      f"need_r2={x.get('need_r2')} ({x.get('reason')})")


if __name__ == "__main__":
    main()
