#!/usr/bin/env python3
"""Build selection rows for the blind_0020 corrected-RS controls after training."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
SID = "blind_0020"
RUNS = {"swin": "RSfix_blind_0020_swin", "swinsg": "RSfix_blind_0020_swinsg"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    out = P2 / "selection"
    out.mkdir(exist_ok=True)
    rows = []
    for name, tag in RUNS.items():
        log = P2 / "logs" / f"{tag}.log"
        txt = log.read_text(errors="ignore")
        if "RuntimeError" in txt or "loss: nan" in txt:
            raise RuntimeError(f"{log}: training failed")
        m = re.search(r"=== EXP_META: (\{.*?\}) ===", txt, re.S)
        meta = json.loads(m.group(1))
        step = int(re.search(r"Loaded best checkpoint: step (\d+)", txt).group(1))
        psnr = float(re.search(r"Loaded best checkpoint: step \d+ \(Set14 PSNR_RGB=([0-9.]+)", txt).group(1))
        ckdir = P2 / "experiments" / "RSfix" / f"{SID}_{name}" / "checkpoints"
        ck = next(p for p in sorted(ckdir.glob("*.pt")) if p.stem.endswith(f"step{step}"))
        pipe = json.load(open(P2 / "params" / f"{tag}.json"))["pipeline"]
        rec = {
            "run_id": f"RSfix_0020_{name}", "scenario_id": SID, "support_set": "setA",
            "checkpoint": str(ck.relative_to(ROOT)), "checkpoint_sha256": sha(ck),
            "checkpoint_step": step, "support_psnr": psnr,
            "predicted_pipeline": [[s["function"], int(s["severity"])] for s in pipe],
            "exp_meta": meta, "cell": f"RSfix_{name}",
        }
        rows.append(rec)
        p = out / f"selection_RSfix_0020_{name}.jsonl"
        p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        print(name, "step", step, "support", psnr, "->", p)
    print(json.dumps([{k: r[k] for k in ("run_id", "checkpoint_step", "support_psnr")} for r in rows], indent=2))


if __name__ == "__main__":
    main()
