#!/usr/bin/env python3
"""Fine-tune N2N on the 5 SIDD support pairs (self-supervised, same budget as
the paper's N2N-ft: 241,504 samples, batch 4, 1000 patches/epoch).

Run in the n2n env. The degraded support blocks are the only training inputs;
no clean/GT pixels are used for training or checkpoint selection.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "benchmark/Neighbor2Neighbor"))
from arch_unet import UNet  # noqa: E402

M_BLIND_SAMPLES = 241504
PATCH_SIZE = 256
BATCH_SIZE = 4
LR = 3e-4
GAMMA = 0.5
MILESTONES = [20, 40, 60, 80]
PATCHES_PER_EPOCH = 1000


class N2NDataset(Dataset):
    def __init__(self, img_paths, patch_size=PATCH_SIZE, length=PATCHES_PER_EPOCH):
        self.patch_size = patch_size
        self.length = length
        self._imgs = [np.array(Image.open(p).convert("RGB"), dtype=np.uint8) for p in img_paths]
        self._shapes = [a.shape[:2] for a in self._imgs]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        i = np.random.randint(len(self._imgs))
        img = self._imgs[i]
        h, w = self._shapes[i]
        y = np.random.randint(0, h - self.patch_size + 1)
        x = np.random.randint(0, w - self.patch_size + 1)
        patch = img[y:y + self.patch_size, x:x + self.patch_size]
        t = torch.from_numpy(patch).permute(2, 0, 1).float().div_(255.0)
        return t[:, 0::2, 0::2], t[:, 0::2, 1::2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--support-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-checkpoint", default=str(
        ROOT / "benchmark/Neighbor2Neighbor/pretrained_model/model_gauss5-50_b4e100r02.pth"))
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu_id)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    imgs = sorted(Path(args.support_dir).glob("degraded_*.png"))
    assert len(imgs) == 5, imgs
    epochs = max(10, math.ceil(M_BLIND_SAMPLES / PATCHES_PER_EPOCH))
    steps_per_epoch = PATCHES_PER_EPOCH // BATCH_SIZE

    model = UNet(in_nc=3, out_nc=3, n_feature=48).to(device)
    model.load_state_dict(torch.load(args.init_checkpoint, map_location=device,
                                     weights_only=True))
    ds = N2NDataset(imgs)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4,
                        pin_memory=True, prefetch_factor=2, persistent_workers=True)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=[int(epochs * m / 100) for m in MILESTONES], gamma=GAMMA)
    save_every = max(1, math.ceil(epochs / 10))
    model.train()
    t0 = time.time()
    for epoch in range(epochs):
        ep_loss = 0.0
        for x1, x2 in loader:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x1), x2)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sched.step()
        elapsed = time.time() - t0
        eta = elapsed / (epoch + 1) * (epochs - epoch - 1)
        if (epoch + 1) % save_every == 0 or epoch == epochs - 1:
            torch.save(model.state_dict(), out / f"n2n_ft_epoch{epoch+1}.pth")
            print(f"epoch {epoch+1}/{epochs} loss={ep_loss/steps_per_epoch:.6f} "
                  f"lr={sched.get_last_lr()[0]:.2e} [{elapsed:.0f}s/{eta:.0f}s] saved",
                  flush=True)
        elif (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{epochs} loss={ep_loss/steps_per_epoch:.6f} "
                  f"lr={sched.get_last_lr()[0]:.2e} [{elapsed:.0f}s/{eta:.0f}s]", flush=True)
    final = out / "n2n_ft.pth"
    torch.save(model.state_dict(), final)
    print(f"final model -> {final}")


if __name__ == "__main__":
    main()
