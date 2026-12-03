#!/usr/bin/env python3
"""Evaluate the official DFPIR 5D checkpoint on the 24 synthetic scenarios with
the official CLIP task prompts, on the same hybrid fixed-LQ test set as DS-1017.

Prompt mapping is frozen in P1_DFPIR_official/protocol.json from the GT task
label (oracle task label; disclosed; not selected by test PSNR).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark/DFPIR"))
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))
from net.model import ChannelShuffle_skip_textguaid  # noqa: E402
from eval_checkpoint import (load_rgb, to_tensor, psnr, ssim, lpips_fn,
                             make_lq, sha256_bytes)  # noqa: E402

FIXED = ROOT / "rebuttal_runs/E1E2_fixed_lq"
FIXED_SCEN = {"blind_0003", "blind_0005", "blind_0017", "blind_0018",
              "blind_0020", "blind_0022", "blind_0023"}
DATASETS = {
    "DIV2K": sorted((ROOT / "datasets/DIV2K/DIV2K_valid_HR").glob("*.png")),
    "LSDIR": sorted((ROOT / "datasets/LSDIR/val1/HR/val").glob("*.png")),
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def pairs_for(sid, ds, pipeline):
    if sid in FIXED_SCEN:
        idx = json.load(open(FIXED / sid / "index.json", encoding="utf-8"))
        return [(p["image_id"], ROOT / p["clean_path"], ROOT / p["lq_path"], p["lq_sha256"])
                for p in idx["pairs"] if p["dataset"] == ds]
    out = []
    for p in DATASETS[ds]:
        clean = load_rgb(p)
        lq = make_lq(clean, sid, f"{ds}/{p.stem}", pipeline, "v1")
        out.append((p.stem, p, lq, sha256_bytes(lq.tobytes())))
    return out


@torch.no_grad()
def infer(model, text_code, lq, tile):
    _, _, h, w = lq.shape
    if tile and max(h, w) > tile:
        pred = torch.zeros(1, 3, h, w, device=lq.device)
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y2, x2 = min(y + tile, h), min(x + tile, w)
                t = lq[:, :, y:y2, x:x2]
                th, tw = t.shape[2], t.shape[3]
                if th < tile or tw < tile:
                    t = F.pad(t, (0, tile - tw, 0, tile - th))
                ph = (16 - t.shape[2] % 16) % 16
                pw = (16 - t.shape[3] % 16) % 16
                if ph or pw:
                    t = F.pad(t, (0, pw, 0, ph), mode="reflect")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = model(t, text_code.expand(t.shape[0], -1))
                pred[:, :, y:y2, x:x2] = o[:, :, :th, :tw].float()
        return pred.clamp(0, 1)
    ph = (16 - h % 16) % 16
    pw = (16 - w % 16) % 16
    t = F.pad(lq, (0, pw, 0, ph), mode="reflect") if ph or pw else lq
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o = model(t, text_code.expand(t.shape[0], -1))
    return o[:, :, :h, :w].float().clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-id", type=int, required=True)
    ap.add_argument("--shard-id", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--tile", type=int, default=1024)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu_id)
    device = torch.device("cuda")
    shard = args.shard_id if args.shard_id is not None else args.gpu_id
    proto = json.load(open(args.protocol, encoding="utf-8"))
    scens = proto["scenarios"]
    sids = [s for i, s in enumerate(sorted(scens)) if i % args.num_shards == shard]

    import clip
    clip_model, _ = clip.load("ViT-B/32", device=device)
    for p in clip_model.parameters():
        p.requires_grad = False
    code_cache = {}

    def text_code(prompt):
        if prompt not in code_cache:
            with torch.no_grad():
                code_cache[prompt] = clip_model.encode_text(
                    clip.tokenize([prompt]).to(device)).to(dtype=torch.float32)
        return code_cache[prompt]

    ckpt = ROOT / proto["checkpoint"]
    ck_hash = sha_file(ckpt)
    model = ChannelShuffle_skip_textguaid(device=device).to(device)
    ck = torch.load(ckpt, map_location=device)
    sd = ck.get("state_dict", ck.get("params", ck.get("model", ck)))
    model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"[P1] checkpoint sha256={ck_hash[:16]} scenarios={len(sids)}", flush=True)

    out = open(args.out, "a")
    for sid in sids:
        rec = scens[sid]
        prompt = rec["prompt_text"]
        code = text_code(prompt)
        for ds in ("DIV2K", "LSDIR"):
            pairs = pairs_for(sid, ds, rec["pipeline"])
            assert len(pairs) == (100 if ds == "DIV2K" else 250), (sid, ds, len(pairs))
            for image_id, clean_p, lq_or_np, lq_sha in pairs:
                clean = to_tensor(load_rgb(clean_p)).cuda()
                if isinstance(lq_or_np, np.ndarray):
                    lq_t = to_tensor(lq_or_np)
                else:
                    lq_t = to_tensor(load_rgb(lq_or_np))
                lq_t = lq_t.unsqueeze(0).cuda()
                pred = infer(model, code, lq_t, args.tile)
                r = {"run_id": f"P1_DFPIR_official_{sid}", "scenario_id": sid,
                     "dataset": ds, "image_id": image_id,
                     "checkpoint": proto["checkpoint"], "checkpoint_sha256": ck_hash,
                     "text_prompt": prompt, "prompt_key": rec["prompt_key"],
                     "prompt_source": proto["prompt_source"], "tile": args.tile,
                     "lq_sha256": lq_sha,
                     "psnr_rgb": psnr(pred[0], clean), "ssim_rgb": ssim(pred[0], clean),
                     "lpips_vgg": float(lpips_fn()(pred * 2 - 1, clean.unsqueeze(0) * 2 - 1).item())}
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
        print(f"[P1] {sid} done ({rec['prompt_key']})", flush=True)
    out.close()


if __name__ == "__main__":
    main()
