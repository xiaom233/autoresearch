#!/usr/bin/env python3
"""Collect deterministic-controller training results and build the eval selection."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQ = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS/nonllm_seta"
SCEN = [f"blind_{i:04d}" for i in range(1, 25)]


def main():
    rows, report = [], []
    for sid in SCEN:
        rec = {"scenario_id": sid, "done": False, "nan": False,
               "best_step": None, "support_psnr": None}
        log = REQ / "logs" / f"{sid}_train.log"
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
                ck = REQ / "experiments" / sid / "checkpoints" / f"{sid}_step{rec['best_step']}.pt"
                if ck.exists():
                    rows.append({
                        "run_id": f"NonLLM_{sid}", "scenario_id": sid,
                        "name": f"nonllm_{sid}", "selected_round": "nonllm",
                        "checkpoint": str(ck.relative_to(ROOT)),
                        "support_psnr": rec["support_psnr"],
                        "exp_meta": json.loads(mm.group(1)),
                    })
                    rec["checkpoint"] = str(ck.relative_to(ROOT))
        report.append(rec)
    with open(REQ / "selection_nonllm.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (REQ / "collect.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"non-LLM done {sum(r['done'] for r in report)}/24; selections {len(rows)}")


if __name__ == "__main__":
    main()
