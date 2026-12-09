#!/usr/bin/env python3
"""Freeze and materialize the AutoIR RS controlled matrix (experiment 2).

3 controlled tasks x 3 architectures x 3 seeds = 27 trainings.
Tasks share one JPEG operator/severity; support HQ list is the E6-B blind_0001
setA five DIV2K-train images; test HQ is DIV2K valid 100 + LSDIR val 250.
Run with the locked python3.10 env so LQ generation matches the canonical
simulator environment.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal_runs/DC_CLR_RS_VIS"
EXP2 = OUT / "exp2"
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))
sys.path.insert(0, str(ROOT))

from eval_checkpoint import make_lq  # noqa: E402
from x_distortion import add_distortion  # noqa: E402

SUPPORT_IDS = ["0024", "0044", "0584", "0608", "0699"]
DIV2K_VAL = sorted((ROOT / "datasets/DIV2K/DIV2K_valid_HR").glob("*.png"))
LSDIR_VAL = sorted((ROOT / "datasets/LSDIR/val1/HR/val").glob("*.png"))
TASKS = {
    "T1_contrast_jpeg": [{"function": "contrast_strengthen_stretch", "severity": 4},
                         {"function": "compression_jpeg", "severity": 2}],
    "T2_motion_jpeg": [{"function": "blur_motion", "severity": 3},
                       {"function": "compression_jpeg", "severity": 2}],
    "T3_jpeg_only": [{"function": "compression_jpeg", "severity": 2}],
}
ARCHS = {
    "A0_swin_sg": "AR_ATTENTION_TYPE=swin AR_EMBED_DIM=64 AR_WINDOW_SIZE=8 "
                  "AR_USE_SIMPLE_GATE=1 AR_USE_GCM=0",
    "A1_swin_sg_gcm": "AR_ATTENTION_TYPE=swin AR_EMBED_DIM=64 AR_WINDOW_SIZE=8 "
                      "AR_USE_SIMPLE_GATE=1 AR_USE_GCM=1",
    "A2_ocab_sg": "AR_ATTENTION_TYPE=ocab AR_EMBED_DIM=30 AR_WINDOW_SIZE=16 "
                  "AR_USE_SIMPLE_GATE=1 AR_USE_GCM=0",
}
BASE_ENV = ("AR_EPOCH_BUDGET=2 AR_LEARNING_RATE=0.0005 AR_BATCH_SIZE=16 AR_LOSS_FN=l1 "
            "AR_SKIP_FINAL_VAL=1 AR_USE_COLOR_PRE=0 AR_USE_COLOR_MLP=0 "
            "AR_USE_DUAL_BRANCH=0 AR_USE_CSN=0 AR_USE_PCP=0 AR_USE_FREQMOD=0 "
            "AR_USE_CHANNEL_CURVE=0 AR_USE_COLOR_MLP_OUTPUT=0 AR_USE_SCA=0 "
            "AR_USE_GDFN=0 AR_USE_FPRO=0")
SEEDS = [42, 43, 44]


def sha_img(img):
    return hashlib.sha256(np.array(img, dtype=np.uint8).tobytes()).hexdigest()


def save_rgb(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(path)


def main():
    for d in (OUT / "exp1", EXP2 / "params", EXP2 / "support", EXP2 / "test_lq",
              EXP2 / "manifests", OUT / "figures"):
        d.mkdir(parents=True, exist_ok=True)
    task_design = {"tasks": {}, "support_ids": SUPPORT_IDS,
                   "test_hq": {"DIV2K": [str(p.relative_to(ROOT)) for p in DIV2K_VAL],
                               "LSDIR": [str(p.relative_to(ROOT)) for p in LSDIR_VAL]},
                   "notes": "JPEG severity fixed to 2 across all tasks; contrast stretch 4 and "
                            "motion blur 3 follow the project's GT/rule precedents. Physical order "
                            "is blur/contrast before JPEG."}
    support_manifest = {"pairs": []}
    test_manifest = {"tasks": {}}

    for task, pipeline in TASKS.items():
        task_design["tasks"][task] = {"pipeline": pipeline}
        params = EXP2 / "params" / f"{task}.json"
        params.write_text(json.dumps({"pipeline": pipeline}, indent=2), encoding="utf-8")

        # support pairs: DIV2K-train 0024/0044/0584/0608/0699
        sdir = EXP2 / "support" / task
        for i, img_id in enumerate(SUPPORT_IDS):
            src = ROOT / f"datasets/DIV2K/DIV2K_train_HR/{img_id}.png"
            clean = np.array(Image.open(src).convert("RGB"), dtype=np.uint8)
            deg = make_lq(clean, f"CTRL_{task}", f"support/{img_id}", pipeline, "v1")
            save_rgb(clean, sdir / f"clean_{i}.png")
            save_rgb(deg, sdir / f"degraded_{i}.png")
            support_manifest["pairs"].append({
                "task": task, "index": i, "image_id": img_id,
                "clean_sha256": sha_img(clean), "degraded_sha256": sha_img(deg)})

        # test LQ: DIV2K valid 100 + LSDIR val 250
        tm = {"pairs": []}
        for ds, paths in (("DIV2K", DIV2K_VAL), ("LSDIR", LSDIR_VAL)):
            odir = EXP2 / "test_lq" / task / ds
            for p in paths:
                clean = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
                lq = make_lq(clean, f"CTRL_{task}", f"{ds}/{p.stem}", pipeline, "v1")
                dst = odir / f"{p.stem}.png"
                save_rgb(lq, dst)
                tm["pairs"].append({
                    "dataset": ds, "image_id": p.stem,
                    "hq": str(p.relative_to(ROOT)), "lq": str(dst.relative_to(ROOT)),
                    "lq_sha256": sha_img(lq), "hq_sha256": sha_img(clean)})
        test_manifest["tasks"][task] = tm

    (EXP2 / "manifests" / "support_manifest.json").write_text(
        json.dumps(support_manifest, indent=2), encoding="utf-8")
    (EXP2 / "manifests" / "test_lq_manifest.json").write_text(
        json.dumps(test_manifest, indent=2), encoding="utf-8")

    tasks = []
    for seed in SEEDS:  # seed 42 first (pilot seed)
        for task in TASKS:
            for arch, arch_env in ARCHS.items():
                tag = f"{task}_{arch}_seed{seed}"
                params = EXP2 / "params" / f"{task}.json"
                sdir = EXP2 / "support" / task
                ckpt = EXP2 / "experiments" / task / f"{arch}_seed{seed}"
                log = EXP2 / "logs" / f"{tag}.log"
                cmd = (f"CUDA_VISIBLE_DEVICES=GPU_ID AR_PARAMS_PATH={params} "
                       f"AR_VAL_PARAMS_PATH={params} AR_CHALLENGE_DIR={sdir} "
                       f"{BASE_ENV} {arch_env} AR_SEED={seed} "
                       f"AR_CKPT_PREFIX={ckpt} .venv/bin/python3 train.py > {log} 2>&1")
                tasks.append((tag, cmd))
    with open(EXP2 / "tasks.psv", "w") as f:
        for name, cmd in tasks:
            assert "|" not in cmd
            f.write(f"{cmd}|{name}\n")

    protocol = {
        "task": "AutoIR RS controlled matrix (experiment 2)",
        "frozen_at_utc": "2026-12-08",
        "source_commit": "59d98e9",
        "design": "3 tasks x 3 architectures x 3 seeds = 27; seed42 pilot first",
        "tasks": TASKS,
        "architectures": {
            "A0_swin_sg": {"attention_type": "swin", "embed_dim": 64, "window_size": 8,
                           "use_simple_gate": 1, "use_gcm": 0, "params_m": 0.421763},
            "A1_swin_sg_gcm": {"attention_type": "swin", "embed_dim": 64, "window_size": 8,
                               "use_simple_gate": 1, "use_gcm": 1, "params_m": 0.447491},
            "A2_ocab_sg": {"attention_type": "ocab", "embed_dim": 30, "window_size": 16,
                           "use_simple_gate": 1, "use_gcm": 0, "params_m": 0.466923},
        },
        "training": {"epoch_budget": 2, "batch_size": 16, "lr": 5e-4, "loss": "l1",
                     "seed": SEEDS, "strategy": "Direct", "checkpoint": "last step (15092)",
                     "val": "task support 5 pairs (E6-B blind_0001 setA HQ; DIV2K-train)"},
        "test": {"hq": "DIV2K valid 100 + LSDIR val 250",
                 "lq": "materialized via eval_checkpoint.make_lq(task_id, seed-salt v1); "
                       "same files for every architecture/seed",
                 "metrics": "PSNR RGB, SSIM 11x11 Gaussian sigma1.5, VGG-LPIPS"},
        "selector": {"implementation": "rule_controller rs_for (codified rule selector); "
                     "real diagnosis replay on task supports + diagnosis-input intervention",
                     "evidence_level": "rule implementation, not LLM-agent replay (disclosed)"},
    }
    (EXP2 / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    (OUT / "task_design.json").write_text(json.dumps(task_design, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(f"tasks {len(tasks)} -> {EXP2}/tasks.psv")
    print(f"support pairs {len(support_manifest['pairs'])}")
    print(f"test LQ pairs {sum(len(v['pairs']) for v in test_manifest['tasks'].values())}")


if __name__ == "__main__":
    main()
