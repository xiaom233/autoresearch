#!/usr/bin/env python3
"""Build the E6-B setC R1 training queue (launched after the current GPUs free)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "rebuttal_runs/DS1017_ROBUSTNESS/reflection_plan_E6B_setC.json"
OUT = ROOT / "rebuttal_runs/DS1017_ROBUSTNESS/tasks_r1_setC.psv"


def main():
    plan = json.loads(PLAN.read_text())
    names = [p["name"] for p in plan if p.get("status") == "done" and p.get("need_r1")]
    with open(OUT, "w") as f:
        for name in names:
            cmd = f"bash rebuttal_runs/scripts/e6b_full24_train_reflect.sh {name} R1"
            f.write(f"{cmd}|{name}_R1\n")
    print(f"wrote {len(names)} tasks -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
