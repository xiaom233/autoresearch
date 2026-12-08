#!/usr/bin/env python3
"""Replace the poor blind_0020 entry in D0 with the R1-corrected-DC plain-Swin run.

- Copy the RSfix_0020_swin best checkpoint into the D0 experiment directory.
- Replace the blind_0020 row in selection_D0_swin.jsonl (original kept).
- Replace the 350 blind_0020 rows in metrics/D0 with the RSfix evaluation rows
  (original kept under metrics/D0_originalR0DC/).
- Primary P2_swin_* tables are regenerated afterwards by p2_aggregate_swin.py.
"""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
SID = "blind_0020"
RUN = "P2_D0_blind_0020_R1DC"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    src_ck = P2 / "experiments/RSfix/blind_0020_swin/checkpoints/blind_0020_swin_step3773.pt"
    dst_dir = P2 / "experiments/D0/blind_0020/checkpoints"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_ck = dst_dir / "blind_0020_R1DC_step3773.pt"
    if not dst_ck.exists():
        shutil.copy2(src_ck, dst_ck)
    assert sha(src_ck) == sha(dst_ck)
    print("checkpoint:", dst_ck.relative_to(ROOT), sha(dst_ck)[:12])

    sel = P2 / "selection/selection_D0_swin.jsonl"
    backup = P2 / "selection/selection_D0_swin_originalR0DC.jsonl"
    rows = [json.loads(l) for l in open(sel) if l.strip()]
    if not backup.exists():
        shutil.copy2(sel, backup)
    rs_row = json.loads(open(P2 / f"selection/selection_RSfix_0020_swin.jsonl").read().strip())
    for i, r in enumerate(rows):
        if r["scenario_id"] == SID:
            new = dict(rs_row)
            new.update({
                "run_id": RUN, "cell": "D0_swin", "support_set": "setA",
                "checkpoint": str(dst_ck.relative_to(ROOT)), "checkpoint_sha256": sha(dst_ck),
                "checkpoint_step": 3773,
                "dc_note": "R1 corrected DC (blur_glass:3 + contrast_weaken_stretch:4); "
                           "replaces the R0-DC D0 entry",
            })
            rows[i] = new
    rows.sort(key=lambda r: r["scenario_id"])
    with open(sel, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("selection rows:", len(rows), "| 0020 ->", [r["run_id"] for r in rows if r["scenario_id"] == SID])

    # Replace 0020 rows in metrics/D0 with the RSfix eval rows.
    orig_dir = P2 / "metrics/D0_originalR0DC"
    orig_dir.mkdir(exist_ok=True)
    rs_rows = [json.loads(l) for l in open(P2 / "metrics/RSfix/RSfix_0020_swin.jsonl") if l.strip()]
    out_orig = open(orig_dir / f"{SID}.jsonl", "w")
    for p in sorted((P2 / "metrics/D0").glob("*.jsonl")):
        lines = [l for l in open(p) if l.strip()]
        keep = [l for l in lines if json.loads(l)["scenario_id"] != SID]
        if len(keep) != len(lines):
            for l in lines:
                r = json.loads(l)
                if r["scenario_id"] == SID:
                    out_orig.write(l if l.endswith("\n") else l + "\n")
            with open(p, "w") as f:
                f.writelines(keep)
            print("stripped", len(lines) - len(keep), "rows from", p.name)
    out_orig.close()
    fixed = []
    ck_sha = sha(dst_ck)
    for r in rs_rows:
        r = dict(r)
        r.update({"run_id": RUN, "checkpoint": str(dst_ck.relative_to(ROOT)),
                  "checkpoint_sha256": ck_sha, "checkpoint_step": 3773,
                  "support_set": "setA", "selected_round": None})
        fixed.append(r)
    rs_rows = fixed
    # append to gpu0 (aggregation is shard-agnostic)
    with open(P2 / "metrics/D0/D0_gpu0.jsonl", "a") as f:
        for r in rs_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total = sum(1 for p in (P2 / "metrics/D0").glob("*.jsonl") for l in open(p) if l.strip())
    n20 = sum(1 for p in (P2 / "metrics/D0").glob("*.jsonl") for l in open(p)
              if l.strip() and json.loads(l)["scenario_id"] == SID)
    print("metrics/D0 total", total, "| blind_0020", n20)


if __name__ == "__main__":
    main()
