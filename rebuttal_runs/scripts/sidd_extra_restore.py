#!/usr/bin/env python3
"""Restore SIDD real-noise pairs with extra baselines, saving PNG outputs.

Methods have separate model imports, so run each in its own conda env:
  n2n      -> /home/zyli/anaconda3/envs/n2n/bin/python
  mambair  -> /home/zyli/anaconda3/envs/mambair/bin/python
  dip      -> /home/zyli/anaconda3/envs/doubledip/bin/python

Outputs: <out-dir>/clean_<idx>.png (8-bit RGB, same image_id as the pair).
DIP requires --calib-file; run --calibrate-only first on the 5 support pairs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def load_rgb(p):
    return np.array(Image.open(p).convert("RGB"), dtype=np.uint8)


def pairs_in(d):
    pairs = []
    for c in sorted(Path(d).glob("clean_*.png")):
        idx = c.stem.split("_")[1]
        lq = Path(d) / f"degraded_{idx}.png"
        if lq.exists():
            pairs.append((lq, c))
    return pairs


def to_tensor(rgb_u8):
    return torch.from_numpy(rgb_u8).permute(2, 0, 1).float().div(255.0)


def save_rgb(t, path):
    arr = t.detach().float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr, "RGB").save(path)


def load_n2n(ckpt):
    import sys
    sys.path.insert(0, str(ROOT / "benchmark/Neighbor2Neighbor"))
    from arch_unet import UNet
    model = UNet(in_nc=3, out_nc=3, n_feature=48)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model


@torch.no_grad()
def infer_n2n(model, x):
    _, _, h, w = x.shape
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    y = model(x)
    return y[:, :, :h, :w]


def load_mambair():
    import sys
    sys.path.insert(0, str(ROOT / "benchmark/MambaIR-main"))
    from basicsr.archs.mambairv2_arch import MambaIRv2
    cfg = dict(upscale=1, in_chans=3, img_size=128, img_range=1.0, embed_dim=174,
               d_state=16, depths=[6, 6, 6, 6, 6, 6], num_heads=[6, 6, 6, 6, 6, 6],
               window_size=16, inner_rank=64, num_tokens=128,
               convffn_kernel_size=5, mlp_ratio=2)
    model = MambaIRv2(**cfg)
    ck = torch.load(str(ROOT / "benchmark/MambaIR-main/experiments/pretrained_models/"
                             "mambairv2_ColorDN_15.pth"), map_location="cpu", weights_only=True)
    model.load_state_dict(ck["params"], strict=True)
    return model


MEAN = (0.4488, 0.4371, 0.4040)


@torch.no_grad()
def infer_mambair(model, x):
    _, _, h, w = x.shape
    ws = 16
    ph, pw = (ws - h % ws) % ws, (ws - w % ws) % ws
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    y = model(x - mean) + mean
    return y[:, :, :h, :w]


def dip_setup():
    import sys
    if str(ROOT / "benchmark/DoubleDIP") not in sys.path:
        sys.path.insert(0, str(ROOT / "benchmark/DoubleDIP"))
    from net import skip
    from net.noise import get_noise
    from utils.image_io import np_to_torch
    return skip, get_noise, np_to_torch


def dip_build_net(skip, h, w):
    return skip(8, 3, num_channels_down=[8, 16, 32, 64, 128],
                num_channels_up=[8, 16, 32, 64, 128],
                num_channels_skip=[0, 0, 0, 4, 4], upsample_mode="bilinear",
                need_sigmoid=True, need_bias=True, pad="reflection",
                act_fun="LeakyReLU").cuda()


def dip_optimize(modules, degraded, n_steps, seed, return_best_vs=None,
                 max_iter=4000, patience=50):
    """Optimize DIP net to the degraded image for n_steps (or until patience).

    return_best_vs: optional clean tensor; if given, track best PSNR and return it.
    """
    skip, get_noise, np_to_torch = modules
    torch.manual_seed(seed)
    h, w = degraded.shape[1], degraded.shape[2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    deg = np.pad(degraded.numpy(), ((0, 0), (0, ph), (0, pw)), mode="reflect")
    image_t = np_to_torch(deg).cuda()
    noise = get_noise(8, "noise", (image_t.shape[2], image_t.shape[3]), var=1 / 10.0).cuda().detach()
    model = dip_build_net(skip, image_t.shape[2], image_t.shape[3])
    mse = torch.nn.MSELoss().cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = {"psnr": -1.0, "step": 0, "out": None}
    no_improve = 0
    steps = n_steps if n_steps is not None else max_iter
    for step in range(steps):
        opt.zero_grad()
        out = model(noise)
        loss = mse(out, image_t)
        loss.backward()
        opt.step()
        if return_best_vs is not None:
            with torch.no_grad():
                crop = out[:, :, :h, :w].clamp(0, 1)
                p = float(10 * torch.log10(1.0 / (crop - return_best_vs).pow(2).mean()))
            if p > best["psnr"]:
                best = {"psnr": p, "step": step, "out": crop.cpu()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
    if n_steps is not None:
        with torch.no_grad():
            out = model(noise)[:, :, :h, :w].clamp(0, 1)
        return out[0].cpu(), best
    return None, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["n2n", "mambair", "dip"], required=True)
    ap.add_argument("--pairs-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--checkpoint", default=None, help="N2N checkpoint")
    ap.add_argument("--calib-file", default=None, help="DIP steps JSON")
    ap.add_argument("--support-dir", default=None, help="DIP calibration support pairs")
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--shard-id", type=int, default=None)
    ap.add_argument("--num-gpus", type=int, default=1)
    args = ap.parse_args()
    s = args.shard_id if args.shard_id is not None else args.gpu_id
    torch.cuda.set_device(args.gpu_id)
    device = torch.device("cuda")

    if args.method == "n2n":
        model = load_n2n(args.checkpoint).to(device).eval()
    elif args.method == "mambair":
        model = load_mambair().to(device).eval()
    else:
        modules = dip_setup()

    if args.calibrate_only:
        assert args.method == "dip" and args.support_dir and args.calib_file
        steps, per = [], []
        for i, (lq_p, c_p) in enumerate(pairs_in(args.support_dir)):
            lq = to_tensor(load_rgb(lq_p))
            clean = to_tensor(load_rgb(c_p)).cuda()
            _, best = dip_optimize(modules, lq, None, seed=42 + i, return_best_vs=clean)
            steps.append(best["step"])
            per.append({"index": i, "best_step": best["step"], "psnr": best["psnr"]})
            print(f"[dip-calib] pair{i}: step={best['step']} psnr={best['psnr']:.2f}", flush=True)
        median = int(np.median(steps))
        Path(args.calib_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.calib_file).write_text(json.dumps(
            {"median_steps": median, "per_pair": per, "support_dir": args.support_dir},
            indent=2, ensure_ascii=False))
        print(f"[dip-calib] median steps = {median}")
        return

    assert args.pairs_dir and args.out_dir
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = pairs_in(args.pairs_dir)
    pairs = [p for i, p in enumerate(pairs) if i % args.num_gpus == s]
    dip_steps = None
    if args.method == "dip":
        dip_steps = json.load(open(args.calib_file))["median_steps"]
        print(f"[dip] fixed steps = {dip_steps}", flush=True)

    for i, (lq_p, c_p) in enumerate(pairs):
        dst = out_dir / c_p.name
        if dst.exists():
            continue
        x = to_tensor(load_rgb(lq_p)).unsqueeze(0).to(device)
        if args.method == "n2n":
            y = infer_n2n(model, x)
        elif args.method == "mambair":
            y = infer_mambair(model, x)
        else:
            y, _ = dip_optimize(modules, x[0].cpu(), dip_steps,
                                seed=42 + int(c_p.stem.split("_")[1]))
            y = y.unsqueeze(0).to(device)
        save_rgb(y[0], dst)
        if (i + 1) % 20 == 0:
            print(f"[{args.method}] shard{s}: {i+1}/{len(pairs)}", flush=True)
    print(f"[{args.method}] shard{s} done: {len(pairs)} pairs -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
