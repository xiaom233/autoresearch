#!/usr/bin/env python3
"""Build combined AutoIR evaluation selections on the canonical fixed LQ.

Groups: rep1, rep2, rep3, setA, setB, setC (robustness six runs) and D
(predicted R0 chain, Swin+SG) for the GT-chain comparison.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQ = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS/eval"
E6A = ROOT / "rebuttal_runs/E6A_full24"
E6B = ROOT / "rebuttal_runs/E6B_full24"
ROB = ROOT / "rebuttal_runs/DS1017_ROBUSTNESS"


def load(path):
    return [json.loads(l) for l in open(path)]


def main():
    REQ.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in load(E6A / "selection_final.jsonl"):
        r["group"] = f"rep{r['rep']}"
        rows.append(r)
    for r in load(ROB / "selection_E6A_rep3.jsonl"):
        r["group"] = "rep3"
        rows.append(r)
    for r in load(E6B / "selection_final.jsonl"):
        r["group"] = r["support_set"]
        rows.append(r)
    for r in load(ROB / "selection_E6B_setC.jsonl"):
        r["group"] = "setC"
        rows.append(r)
    with open(REQ / "selection_robustness_all.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    d = load(ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation/selection/selection_D_dc.jsonl")
    for r in d:
        r["group"] = "D_predicted_R0"
    with open(REQ / "selection_D_predicted.jsonl", "w") as f:
        for r in d:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"robustness rows {len(rows)}; D rows {len(d)}")


if __name__ == "__main__":
    main()
