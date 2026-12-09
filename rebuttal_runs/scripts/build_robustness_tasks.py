#!/usr/bin/env python3
"""Build the DS-1017 robustness R0 training queue (E6-A rep3 + E6-B setC)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal_runs/DS1017_ROBUSTNESS"
SCENARIOS = [f"blind_{i:04d}" for i in range(1, 25)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for sid in SCENARIOS:
        name = f"{sid}_rep3"
        cmd = f"bash rebuttal_runs/scripts/e6a_full24_train_one.sh {name}"
        tasks.append((name, cmd))
    for sid in SCENARIOS:
        name = f"{sid}_setC"
        cmd = f"bash rebuttal_runs/scripts/e6b_full24_train_one.sh {name}"
        tasks.append((name, cmd))
    psv = OUT / "tasks_r0.psv"
    with open(psv, "w") as f:
        for name, cmd in tasks:
            assert "|" not in cmd
            f.write(f"{cmd}|{name}\n")
    manifest = {
        "batches": {"E6A_rep3": [t[0] for t in tasks[:24]],
                    "E6B_setC": [t[0] for t in tasks[24:]]},
        "total": len(tasks),
        "queue": str(psv.relative_to(ROOT)),
        "note": "each command waits for predicted_params.json (and training_strategy.json for setC)",
    }
    (OUT / "tasks_r0_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(tasks)} tasks -> {psv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
