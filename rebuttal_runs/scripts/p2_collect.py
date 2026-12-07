#!/usr/bin/env python3
"""Collect P2 A/D training results into selection JSONL files (after training)."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
E6B = ROOT / "rebuttal_runs/E6B_full24"
SID = [f"blind_{i:04d}" for i in range(1, 25)]
NON_DEFAULT = {"blind_0012", "blind_0018", "blind_0020"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def parse_run(cell, sid):
    log = P2 / "logs" / f"{cell}_{sid}.log"
    txt = log.read_text(errors="ignore")
    if "RuntimeError" in txt or "loss: nan" in txt:
        raise RuntimeError(f"{log} failed (runtime error or NaN)")
    if "Loaded best checkpoint" not in txt:
        raise RuntimeError(f"{log} not complete (no best checkpoint line)")
    m = re.search(r"=== EXP_META: (\{.*?\}) ===", txt, re.S)
    meta = json.loads(m.group(1))
    step = int(re.search(r"Loaded best checkpoint: step (\d+)", txt).group(1))
    psnr = float(re.search(r"Loaded best checkpoint: step \d+ \(Set14 PSNR_RGB=([0-9.]+)", txt).group(1))
    ck = P2 / "experiments" / cell / sid / "checkpoints" / f"{sid.replace('blind_', 'P2_')}_step{step}.pt"
    cands = sorted((P2 / "experiments" / cell / sid / "checkpoints").glob("*.pt"))
    if not ck.exists():
        ck = [p for p in cands if p.stem.endswith(f"step{step}")][0]
    params = json.load(open(P2 / "params" / f"{cell}_{sid}.json"))["pipeline"]
    return {
        "run_id": f"P2_{cell}_{sid}", "scenario_id": sid, "support_set": "setA",
        "checkpoint": str(ck.relative_to(ROOT)), "checkpoint_sha256": sha(ck),
        "checkpoint_step": step, "support_psnr": psnr,
        "predicted_pipeline": [[s["function"], int(s["severity"])] for s in params],
        "exp_meta": meta, "cell": cell,
    }


def main():
    a = [parse_run("A", sid) for sid in SID]
    # B reuses exp40 Qwen checkpoints; selection_B_qwen.jsonl is built by
    # reuse_p2_b_qwen.py (setA support PSNR over the four saved steps).
    b = [json.loads(l) for l in open(P2 / "selection/selection_B_qwen.jsonl") if l.strip()]
    c = [parse_run("C", sid) for sid in SID]
    a0 = [parse_run("A0", sid) for sid in SID]
    b0 = [parse_run("B0", sid) for sid in SID]
    c0 = [parse_run("C0", sid) for sid in SID]
    d0 = [parse_run("D0", sid) for sid in SID]
    d_new = [parse_run("D", sid) for sid in sorted(NON_DEFAULT)]
    e = [json.loads(l) for l in open(P2 / "selection/E_dc_rs.jsonl") if l.strip()]
    f = [json.loads(l) for l in open(P2 / "selection/F_full.jsonl") if l.strip()]
    d_reuse = []
    for r in e:
        if r["scenario_id"] in NON_DEFAULT:
            continue
        r = dict(r)
        r["run_id"] = f"P2_D_{r['scenario_id']}"
        r["cell"] = "D_dc"
        d_reuse.append(r)
    d = d_reuse + d_new
    for name, rows in (("A_random", a), ("B_qwen", b), ("C_dc_star", c),
                       ("D_dc", d), ("E_dc_rs", e), ("F_full", f),
                       ("A0_random_swin", a0), ("B0_qwen_swin", b0),
                       ("C0_dc_star_swin", c0), ("D0_swin", d0)):
        assert len(rows) == 24, (name, len(rows))
        for r in rows:
            assert (ROOT / r["checkpoint"]).exists(), r["checkpoint"]
            assert sha(ROOT / r["checkpoint"]) == r["checkpoint_sha256"], r["run_id"]
        with open(P2 / "selection" / f"selection_{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows))
    print("A/B/C/D/E/F + A0/B0/C0/D0 selections written")


if __name__ == "__main__":
    main()
