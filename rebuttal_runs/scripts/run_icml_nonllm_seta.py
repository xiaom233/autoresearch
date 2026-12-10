#!/usr/bin/env python3
"""E1 deterministic rule controller replayed on E6-B setA supports.

Reuses the frozen rule controller's analyze/aggregate/candidate/scoring code
while pointing CH to symlinked setA challenge dirs and OUT to the request dir.
Produces per-scenario decisions with candidate chains and simulation counts.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))
import rule_controller as rc  # noqa: E402

REQ = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS/nonllm_seta"


def main():
    rc.CH = REQ / "challenges"
    rc.OUT = REQ
    for d in ("decisions", "params", "cache", "logs"):
        (REQ / d).mkdir(parents=True, exist_ok=True)
    scenarios = ",".join(f"blind_{i:04d}" for i in range(1, 25))
    args = SimpleNamespace(scenarios=scenarios, workers=5, timeout=1200)
    rc.plan(args)
    # summary
    rows = []
    for i in range(1, 25):
        sid = f"blind_{i:04d}"
        dec = json.load(open(REQ / "decisions" / f"{sid}.json"))
        if dec.get("status") != "ok":
            rows.append({"scenario_id": sid, "status": dec.get("status")})
            continue
        chosen = dec.get("pipeline_R1") if dec.get("r1_improved_expected") else dec.get("pipeline_R0")
        rows.append({
            "scenario_id": sid, "status": "ok",
            "pipeline_R0": dec.get("pipeline_R0"),
            "pipeline_R1": dec.get("pipeline_R1"),
            "chosen_pipeline": chosen,
            "r1_improved_expected": dec.get("r1_improved_expected"),
            "candidates_tested": dec.get("candidates_tested"),
            "rule_id": dec.get("rs_rule"),
            "low_confidence_R0": dec.get("low_confidence_R0"),
        })
    (REQ / "nonllm_summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print("wrote", REQ / "nonllm_summary.json")


if __name__ == "__main__":
    main()
