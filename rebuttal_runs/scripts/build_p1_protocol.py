#!/usr/bin/env python3
"""Rebuild the P1 DFPIR protocol from exp41 GT (local evaluation side only).

The generated protocol contains GT pipelines and is therefore kept local
(chmod 600), not committed. Mapping is frozen from the GT task label, not
selected by test PSNR.
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal_runs/DS1017_REPAIR/P1_DFPIR_official/protocol.json"
CK = ("benchmark/DFPIR/DFPIR-5D-pn31.29-0.8889_pr37.62-0.9779_ph31.64-0.9794_"
      "pb28.82-0.8734_pl23.82-0.8428_avr30.64-0.9125.pth.tar")
SID = [f"blind_{i:04d}" for i in range(1, 25)]
PROMPTS = {
    "denoise25": "Gaussian noise with a standard deviation of 25",
    "derain": "Rain degradation with rain lines",
    "dehaze": "Hazy degradation with normal haze",
    "deblur_motion": "Blur degradation with motion blur",
    "lowlight": "Lowlight degradation",
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def pick(pipeline):
    fns = [x["function"] for x in pipeline]
    if any(f.startswith("noise_") for f in fns):
        return "denoise25", "noise present -> official denoise sigma25 prompt"
    if any(f.startswith("blur_") for f in fns):
        return "deblur_motion", "noise absent, blur present -> official motion-deblur prompt"
    if any(f.startswith(("brightness_", "contrast_", "saturate_")) for f in fns):
        return "lowlight", "noise/blur absent, global present -> lowlight prompt (fallback)"
    return "denoise25", "compression-only -> denoise sigma25 fallback"


def main():
    scen = {}
    for s in SID:
        p = json.load(open(ROOT / f"exp41/degradation_gt/{s}_params.json"))["pipeline"]
        key, rule = pick(p)
        scen[s] = {"pipeline": p, "prompt_key": key,
                   "prompt_text": PROMPTS[key], "rule": rule}
    proto = {
        "task": "P1_DFPIR_official_synthetic",
        "model": "official DFPIR 5D release",
        "checkpoint": CK, "checkpoint_sha256": sha_file(ROOT / CK),
        "official_prompts": PROMPTS,
        "prompt_source": "GT task-label mapping (oracle task label); frozen before test; not selected by test PSNR",
        "mapping_priority": ["noise -> denoise25", "blur -> deblur_motion",
                             "global -> lowlight", "compression-only -> denoise25 fallback"],
        "test_protocol": "same hybrid fixed-LQ as DS-1017: E1E2_fixed_lq for 7 scenarios, deterministic make_lq seed-salt v1 for 17; DIV2K 100 + LSDIR 250 per scenario",
        "metric_version": "psnr_rgb_v1|ssim_gauss11x11_s1.5|lpips_vgg",
        "scenarios": scen,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")
    os.chmod(OUT, 0o600)
    print(f"wrote {OUT} (chmod 600)")


if __name__ == "__main__":
    main()
