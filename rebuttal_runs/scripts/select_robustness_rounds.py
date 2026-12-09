#!/usr/bin/env python3
"""Select rep3/setC checkpoints across rounds by best support PSNR."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = [f"blind_{i:04d}" for i in range(1, 25)]
BATCHES = {
    "E6A_rep3": {"out": ROOT / "rebuttal_runs/E6A_full24",
                 "names": [f"{s}_rep3" for s in SCENARIOS]},
    "E6B_setC": {"out": ROOT / "rebuttal_runs/E6B_full24",
                 "names": [f"{s}_setC" for s in SCENARIOS]},
}
ROUNDS = ["R0", "R1", "R2"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def parse(name, rnd, out):
    if rnd == "R0":
        log = out / "logs" / f"{name}.log"
        ckdir = out / "experiments" / name / "checkpoints"
        ckname = f"{name}_step"
    else:
        log = out / "logs" / f"{name}_{rnd}.log"
        ckdir = out / "experiments" / f"{name}_{rnd}" / "checkpoints"
        ckname = f"{name}_{rnd}_step"
    if not log.exists():
        return None
    txt = log.read_text(errors="ignore")
    if "TRAIN END" not in txt:
        return None
    mm = re.search(r"=== EXP_META: (\{.*?\}) ===", txt, re.S)
    if not mm:
        return None
    exp_meta = json.loads(mm.group(1))
    m = re.search(r"Loaded best checkpoint: step (\d+) \(Set14 PSNR_RGB=([0-9.]+|nan)\)", txt)
    if not m:
        return None
    step, psnr = int(m.group(1)), m.group(2)
    if psnr == "nan" or "loss: nan" in txt:
        return None
    ck = ckdir / f"{ckname}{step}.pt"
    if not ck.exists():
        return None
    pfile = out / "challenges" / name / (
        "predicted_params.json" if rnd == "R0" else f"predicted_params_{rnd}.json")
    if not pfile.exists():
        return None
    pipe = [[s["function"], int(s["severity"])]
            for s in json.load(open(pfile))["pipeline"]]
    return {"round": rnd, "checkpoint": str(ck.relative_to(ROOT)),
            "checkpoint_sha256": sha_file(ck), "checkpoint_step": step,
            "support_psnr": float(psnr), "predicted_pipeline": pipe,
            "exp_meta": exp_meta}


def main():
    for batch, cfg in BATCHES.items():
        rows = []
        for name in cfg["names"]:
            cands = [x for x in (parse(name, r, cfg["out"]) for r in ROUNDS) if x]
            if not cands:
                print(f"[warn] no usable checkpoint {name}")
                continue
            best = max(cands, key=lambda x: (x["support_psnr"], -ROUNDS.index(x["round"])))
            rows.append({
                "run_id": f"{batch}_{name}", "scenario_id": name.rsplit("_", 1)[0],
                "batch": batch, "name": name,
                "selected_round": best["round"],
                "checkpoint": best["checkpoint"],
                "checkpoint_sha256": best["checkpoint_sha256"],
                "checkpoint_step": best["checkpoint_step"],
                "support_psnr": best["support_psnr"],
                "available_rounds": [x["round"] for x in cands],
                "round_support_psnr": {x["round"]: x["support_psnr"] for x in cands},
                "predicted_pipeline": best["predicted_pipeline"],
                "exp_meta": best["exp_meta"],
            })
        path = ROOT / f"rebuttal_runs/DS1017_ROBUSTNESS/selection_{batch}.jsonl"
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{batch}: {len(rows)} selections -> {path.relative_to(ROOT)}")
        from collections import Counter
        print(" ", Counter(r["selected_round"] for r in rows))


if __name__ == "__main__":
    main()
