#!/usr/bin/env python3
"""N2N self-supervised adaptation on the 5 E6-B setA LQ images of one scenario.

Same implementation/budget as scripts/n2n_finetune.py (official gauss5-50
initial weights, 1,000 patches/epoch, 242 epochs, batch 4, Adam 3e-4), but
training inputs are the scenario's setA support LQ and no inference is run.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark/Neighbor2Neighbor"))
from arch_unet import UNet  # noqa: E402

PATCH = 256
BATCH = 4
LR = 3e-4
GAMMA = 0.5
MILESTONES = [20, 40, 60, 80]
PATCHES_PER_EPOCH = 1000
SAMPLES = 241504
WORKERS = 4
CKPT = ROOT / "benchmark/Neighbor2Neighbor/pretrained_model/model_gauss5-50_b4e100r02.pth"


class N2NDataset(Dataset):
    def __init__(self, paths, length):
        self.length = length
        self.imgs = [np.array(Image.open(p).convert("RGB"), dtype=np.uint8) for p in paths]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        img = self.imgs[np.random.randint(len(self.imgs))]
        h, w = img.shape[:2]
        y = np.random.randint(0, h - PATCH + 1)
        x = np.random.randint(0, w - PATCH + 1)
        p = torch.from_numpy(img[y:y + PATCH, x:x + PATCH]).permute(2, 0, 1).float().div_(255.0)
        return p[:, 0::2, 0::2], p[:, 0::2, 1::2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    ch = ROOT / f"rebuttal_runs/E6B_full24/challenges/{args.sid}_setA"
    paths = sorted(ch.glob("degraded_*.png"))
    assert len(paths) == 5, paths
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = UNet(in_nc=3, out_nc=3, n_feature=48).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    ds = N2NDataset([str(p) for p in paths], PATCHES_PER_EPOCH)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=WORKERS,
                        pin_memory=True, prefetch_factor=2, persistent_workers=True)
    epochs = max(10, math.ceil(SAMPLES / PATCHES_PER_EPOCH))
    opt = optim.Adam(model.parameters(), lr=LR)
    sched = optim.lr_scheduler.MultiStepLR(
        opt, milestones=[int(epochs * m / 100) for m in MILESTONES], gamma=GAMMA)
    model.train()
    t0 = time.time()
    for epoch in range(epochs):
        loss_sum = 0.0
        for x1, x2 in loader:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            opt.zero_grad()
            loss = F.mse_loss(model(x1), x2)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
        sched.step()
        if (epoch + 1) % 20 == 0 or epoch + 1 == epochs:
            elapsed = time.time() - t0
            print(f"{args.sid} epoch {epoch+1}/{epochs} loss={loss_sum/250:.6f} "
                  f"lr={sched.get_last_lr()[0]:.2e} {elapsed:.0f}s", flush=True)
    torch.save(model.state_dict(), out / f"{args.sid}.pth")
    print(f"{args.sid} saved {out / (args.sid + '.pth')} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
