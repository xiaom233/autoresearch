#!/usr/bin/env python3
"""Append E6-A rep3 R1 training tasks to the live robustness queue (dedup)."""
import fcntl
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "rebuttal_runs/DS1017_ROBUSTNESS/tasks_r0.psv"
PLAN = ROOT / "rebuttal_runs/DS1017_ROBUSTNESS/reflection_plan_E6A_rep3.json"


def main():
    plan = json.loads(PLAN.read_text())
    names = [p["name"] for p in plan
             if p.get("status") == "done" and p.get("need_r1")]
    lock_path = Path(str(QUEUE) + ".lock")
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        existing = QUEUE.read_text() if QUEUE.exists() else ""
        added = []
        with open(QUEUE, "a") as fq:
            for name in names:
                tag = f"{name}_R1"
                if tag in existing:
                    continue
                cmd = f"bash rebuttal_runs/scripts/e6a_full24_train_reflect.sh {name} R1"
                fq.write(f"{cmd}|{tag}\n")
                added.append(tag)
        fcntl.flock(lf, fcntl.LOCK_UN)
    print(f"appended {len(added)} R1 tasks: {added}")


if __name__ == "__main__":
    main()
