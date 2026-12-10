#!/usr/bin/env python3
"""Build the 24 N2N setA 5-LQ adaptation tasks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS/n2n_ft"
SCEN = [f"blind_{i:04d}" for i in range(1, 25)]


def main():
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "ckpts").mkdir(parents=True, exist_ok=True)
    with open(OUT / "tasks.psv", "w") as f:
        for sid in SCEN:
            log = OUT / "logs" / f"{sid}.log"
            cmd = (f"CUDA_VISIBLE_DEVICES=GPU_ID .venv/bin/python3 "
                   f"rebuttal_runs/scripts/n2n_train_seta_one.py --sid {sid} "
                   f"--out-dir {OUT.relative_to(ROOT)}/ckpts "
                   f"> {log.relative_to(ROOT)} 2>&1")
            assert "|" not in cmd
            f.write(f"{cmd}|{sid}\n")
    print("wrote", len(SCEN), "tasks ->", (OUT / "tasks.psv").relative_to(ROOT))


if __name__ == "__main__":
    main()
