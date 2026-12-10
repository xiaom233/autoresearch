#!/usr/bin/env python3
"""Collect GT-chain training results and build the evaluation selection."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS/gt_chain"
SCEN = [f"blind_{i:04d}" for i in range(1, 25)]


def main():
    rows, report = [], []
    for sid in SCEN:
        log = OUT / "logs" / f"{sid}.log"
        rec = {"scenario_id": sid, "done": False, "nan": False,
               "best_step": None, "support_psnr": None}
        if log.exists():
            txt = log.read_text(errors="ignore")
            rec["done"] = "TRAIN END" in txt
            rec["nan"] = "loss: nan" in txt
            m = re.search(r"Loaded best checkpoint: step (\d+) \(Set14 PSNR_RGB=([0-9.]+|nan)\)", txt)
            if m:
                rec["best_step"] = int(m.group(1))
                rec["support_psnr"] = float(m.group(2)) if m.group(2) != "nan" else None
            mm = re.search(r"=== EXP_META: (\{.*?\}) ===", txt, re.S)
            if mm and rec["best_step"]:
                meta = json.loads(mm.group(1))
                ck = OUT / "experiments" / sid / "checkpoints" / f"{sid}_step{rec['best_step']}.pt"
                if ck.exists():
                    rows.append({
                        "run_id": f"GTchain_{sid}", "scenario_id": sid,
                        "name": f"gt_chain_{sid}", "selected_round": "GTchain",
                        "checkpoint": str(ck.relative_to(ROOT)),
                        "support_psnr": rec["support_psnr"],
                        "exp_meta": meta,
                    })
                    rec["checkpoint"] = str(ck.relative_to(ROOT))
        report.append(rec)
    with open(OUT / "selection_gt_chain.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "collect.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    done = [r for r in report if r["done"]]
    print(f"GT-chain done {len(done)}/24; usable selections {len(rows)}")
    for r in report:
        if not r["done"]:
            print(" pending", r["scenario_id"])


if __name__ == "__main__":
    main()
