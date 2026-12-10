#!/usr/bin/env python3
"""Build the ICML server-request cost/model-identity ledger from existing logs."""
import csv
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQ = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS"


def timing_sum(pattern, field="train_seconds"):
    vals = []
    for f in glob.glob(str(ROOT / pattern)):
        try:
            vals.append(float(json.load(open(f)).get(field, 0)))
        except Exception:
            pass
    return sum(vals) / 3600.0, len(vals)


def wall_sum(logdir):
    """Wall time from EXP_META start timestamp to log mtime (or TRAIN END wall)."""
    from datetime import datetime
    tot, n = 0.0, 0
    for f in glob.glob(str(Path(logdir) / "*.log")):
        txt = Path(f).read_text(errors="ignore")
        m = re.search(r"TRAIN END rc=\d+ wall=(\d+)s", txt)
        if m:
            tot += int(m.group(1)) / 3600.0
            n += 1
            continue
        mm = re.search(r'"timestamp": "([0-9T:.\-]+)"', txt)
        if mm:
            try:
                start = datetime.fromisoformat(mm.group(1)).timestamp()
                end = Path(f).stat().st_mtime
                if end > start:
                    tot += (end - start) / 3600.0
                    n += 1
            except Exception:
                pass
    return tot, n


def r1_wall(logdir, pattern):
    tot, n = 0.0, 0
    for f in glob.glob(str(Path(logdir) / pattern)):
        txt = Path(f).read_text(errors="ignore")
        m = re.search(r"TRAIN END rc=\d+ wall=(\d+)s", txt)
        if m:
            tot += int(m.group(1)) / 3600.0
            n += 1
    return tot, n


def main():
    rows = []
    # historical E6-A/B (documented totals)
    rows.append(["E6-A rep1/rep2 (48 R0 + 9 R1)", 57, 81.12,
                 "documented in rebuttal_plan/02 row", "EXP_META/logs; no token ledger"])
    rows.append(["E6-B setA/setB (48 R0 + 7 R1 + 1 R2)", 56, 82.57,
                 "documented in rebuttal_plan/02 row", "EXP_META/logs; no token ledger"])
    # rep3/setC timing.json
    h, n = timing_sum("rebuttal_runs/E6A_full24/challenges/*_rep3/timing.json")
    h1, n1 = r1_wall(ROOT / "rebuttal_runs/E6A_full24/logs", "*_rep3_R1.log")
    rows.append(["E6-A rep3 (24 R0 + 2 R1)", n + n1, round(h + h1, 3),
                 "R0 timing.json + R1 TRAIN END wall", "R1 walls from logs"])
    h, n = timing_sum("rebuttal_runs/E6B_full24/challenges/*_setC/timing.json")
    h1, n1 = r1_wall(ROOT / "rebuttal_runs/E6B_full24/logs", "*_setC_R1.log")
    rows.append(["E6-B setC (24 R0 + 3 R1)", n + n1, round(h + h1, 3),
                 "R0 timing.json + R1 TRAIN END wall", "R1 walls from logs"])
    # GT chain and non-LLM walls
    h, n = wall_sum(REQ / "gt_chain/logs")
    rows.append(["GT-chain (24 Swin+SG)", n, round(h, 3), "TRAIN END wall", "per-run logs"])
    h, n = wall_sum(REQ / "nonllm_seta/logs")
    rows.append(["non-LLM controller (24 Swin+SG)", n, round(h, 3), "TRAIN END wall", "per-run logs"])
    # N2N-ft
    h, n = 0.0, 0
    for f in glob.glob(str(REQ / "n2n_ft/logs" / "*.log")):
        txt = Path(f).read_text(errors="ignore")
        m = re.search(r"saved .* in (\d+)s", txt)
        if m:
            h += int(m.group(1)) / 3600.0
            n += 1
    rows.append(["N2N-ft setA 5 LQ", n, round(h, 3), "training log final wall", "611 s/run typical"])
    rows.append(["Canonical fixed LQ generation", 8400, None,
                 "24 scenarios x 350 images (CPU)", "rebuttal_runs/ICML_SERVER_REQUESTS/fixed_lq"])
    with open(REQ / "cost_ledger.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "runs_or_images", "gpu_hours", "source", "note"])
        w.writerows(rows)
    md = ["# ICML server-request cost ledger", "",
          "| Stage | Runs/Images | GPU-h | Source | Note |", "|---|---:|---:|---|---|"]
    for r in rows:
        md.append(f"| {r[0]} | {r[1]} | {'' if r[2] is None else r[2]} | {r[3]} | {r[4]} |")
    md += ["", "Missing: per-call API token/cache/price records; LLM wall-clock per phase; "
           "512x512 latency for non-AutoIR methods (MambaIR environment unavailable). "
           "The exp41 historical 101.95 GPU-h / 71 runs covers only its R0-R2 training and is "
           "not a DS-1017 cost substitute.", ""]
    (REQ / "cost_ledger.md").write_text("\n".join(md), encoding="utf-8")
    print(open(REQ / "cost_ledger.md").read())


if __name__ == "__main__":
    main()
