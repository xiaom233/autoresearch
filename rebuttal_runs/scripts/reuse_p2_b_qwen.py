#!/usr/bin/env python3
"""Reuse exp40 Qwen+Direct+Swin checkpoints for P2 cell B.

The exp40 Qwen runs use the same Qwen DC pipelines as exp41/exp40 challenge
predictions, Swin+SG embed64/ws8, 2 epochs, batch 16, LR 5e-4, L1. Only the
validation/checkpoint-selection and test code changed since; training loop,
model and data code are unchanged. We therefore re-select the checkpoint on
the E6-B setA 5 support pairs (the P2 selection rule) instead of retraining.

Writes one JSONL shard per GPU; merge with --merge afterwards.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))
from eval_checkpoint import build_model, load_rgb, to_tensor, infer, psnr  # noqa: E402

P2 = ROOT / "rebuttal_runs/DS1017_REPAIR/P2_ablation"
E6B = ROOT / "rebuttal_runs/E6B_full24"
EXP40 = ROOT / "exp40"
SID = [f"blind_{i:04d}" for i in range(1, 25)]
STEPS = [3773, 7546, 11319, 15092]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def exp_meta(sid):
    txt = (EXP40 / "logs" / f"qwen_direct_swin_{sid}.log").read_text(errors="ignore")
    m = re.search(r"=== EXP_META: (\{.*?\}) ===", txt, re.S)
    if not m:
        raise RuntimeError(f"no EXP_META in exp40 log for {sid}")
    return json.loads(m.group(1))


def support_pairs(sid):
    d = E6B / "challenges" / f"{sid}_setA"
    return [(d / f"clean_{i}.png", d / f"degraded_{i}.png") for i in range(5)]


def eval_support(model, pairs):
    vals = []
    for clean, deg in pairs:
        pred = infer(model, to_tensor(load_rgb(deg)))[0]
        target = to_tensor(load_rgb(clean)).to(pred.device)
        vals.append(psnr(pred, target))
    return float(np.mean(vals)), vals


def run_shard(shard, num_gpus, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"B_support_shard{shard}.jsonl"
    with open(out, "w") as fh:
        for i, sid in enumerate(SID):
            if i % num_gpus != shard:
                continue
            meta = exp_meta(sid)
            pairs = support_pairs(sid)
            best = None
            all_scores = {}
            for step in STEPS:
                ck = (EXP40 / "experiments" / f"qwen_direct_swin_{sid}" /
                      "checkpoints" / f"qwen_direct_swin_{sid}_step{step}.pt")
                if not ck.exists():
                    raise FileNotFoundError(ck)
                model = build_model(meta)
                ckpt = torch.load(ck, map_location=next(model.parameters()).device,
                                  weights_only=True)
                model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
                model.eval()
                mean_psnr, per_pair = eval_support(model, pairs)
                all_scores[step] = {"mean": mean_psnr, "pairs": per_pair}
                if best is None or mean_psnr > best[1]:
                    best = (step, mean_psnr, ck)
                del model
                torch.cuda.empty_cache()
            step, psnr_mean, ck = best
            pipe = json.load(open(EXP40 / "degradation" / f"{sid}_params_qwen.json"))["pipeline"]
            rec = {
                "run_id": f"P2_B_{sid}",
                "scenario_id": sid,
                "support_set": "setA",
                "checkpoint": str(ck.relative_to(ROOT)),
                "checkpoint_sha256": sha_file(ck),
                "checkpoint_step": step,
                "support_psnr": psnr_mean,
                "support_scores": all_scores,
                "predicted_pipeline": [[s["function"], int(s["severity"])] for s in pipe],
                "exp_meta": meta,
                "cell": "B_qwen",
                "provenance": "exp40 qwen_direct_swin run reused; setA support re-selection",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[shard{shard}] {sid}: step={step} support={psnr_mean:.4f}", flush=True)
    print(f"wrote {out}")


def merge(out_dir):
    rows = []
    for p in sorted(out_dir.glob("B_support_shard*.jsonl")):
        rows += [json.loads(l) for l in open(p) if l.strip()]
    rows.sort(key=lambda r: r["scenario_id"])
    assert len(rows) == 24, len(rows)
    for r in rows:
        assert (ROOT / r["checkpoint"]).exists()
        assert sha_file(ROOT / r["checkpoint"]) == r["checkpoint_sha256"]
    dst = P2 / "selection" / "selection_B_qwen.jsonl"
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"merged {len(rows)} -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-id", type=int, default=None)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--out-dir", default=str(P2 / "selection" / "B_support"))
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    if args.merge:
        merge(out_dir)
    else:
        if args.shard_id is None:
            raise SystemExit("--shard-id required unless --merge")
        run_shard(args.shard_id, args.num_gpus, out_dir)


if __name__ == "__main__":
    main()
