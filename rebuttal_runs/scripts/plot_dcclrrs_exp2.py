#!/usr/bin/env python3
"""Exp2 figures B1/B2: task x module heatmaps plus selector intervention.

B1: cell text = delta PSNR vs the plain-Swin base (A0), zero-centred dB colour
    scale fixed across the whole matrix; row maximum in bold; the architecture
    chosen by the real RS replay outlined.
B2: same layout and colour scale, cell text = absolute PSNR.
B2_input: deterministic selector choices under the controlled diagnosis bundles.
B1_seeds: per-seed delta points and paired image-bootstrap intervals.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
EXP2 = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/exp2"
FIG = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/figures"
TASKS = ["T1_contrast_jpeg", "T2_motion_jpeg", "T3_jpeg_only"]
TASK_LABEL = {"T1_contrast_jpeg": "Contrast stretch + JPEG",
              "T2_motion_jpeg": "Motion blur + JPEG",
              "T3_jpeg_only": "JPEG only"}
ARCHS = ["A0_swin_sg", "A1_swin_sg_gcm", "A2_ocab_sg"]
ARCH_LABEL = {"A0_swin_sg": "Swin base", "A1_swin_sg_gcm": "Swin + GCM",
              "A2_ocab_sg": "Swin + OCAB"}
DELTA_NAME = {"A1_swin_sg_gcm": "GCM", "A2_ocab_sg": "OCAB"}
DATASETS = ["DIV2K", "LSDIR"]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def load():
    s = json.load(open(EXP2 / "summary.json"))
    sel = json.load(open(EXP2 / "selector_replay.json"))
    return s, sel


def chosen_arch(sel, task):
    t = sel["tasks"].get(task, {})
    if "arch" not in t:
        return None
    arch = t["arch"]
    if arch.get("attention_type") == "ocab":
        return "A2_ocab_sg"
    if arch.get("use_gcm"):
        return "A1_swin_sg_gcm"
    return "A0_swin_sg"


def heatmap(ax, s, ds, mode, vmax, sel):
    z = np.full((len(TASKS), len(ARCHS)), np.nan)
    txt = [["" for _ in ARCHS] for _ in TASKS]
    for i, t in enumerate(TASKS):
        row = []
        for j, a in enumerate(ARCHS):
            c = s["per_task"][t][a][ds]
            if c.get("psnr") is None:
                txt[i][j] = "fail"
                continue
            if a == "A0_swin_sg":
                d = 0.0
            else:
                dk = s["cells"].get(f"{t}|{DELTA_NAME[a]}_minus_A0|{ds}")
                if not dk or dk.get("delta_psnr") is None:
                    txt[i][j] = "fail"
                    continue
                d = dk["delta_psnr"]
            z[i, j] = d
            row.append((d if mode == "delta" else c["psnr"], j))
            txt[i][j] = f"{d:+.2f}" if mode == "delta" else f"{c['psnr']:.2f}"
        if row:
            _, m = max(row)
            txt[i][m] = r"$\mathbf{" + txt[i][m] + r"}$"
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#DDDDDD")
    im = ax.imshow(np.ma.masked_invalid(z), cmap=cmap, vmin=-vmax, vmax=vmax,
                   aspect="auto")
    for i in range(len(TASKS)):
        for j in range(len(ARCHS)):
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=8.5,
                    color="black")
    ax.set_xticks(range(len(ARCHS)))
    ax.set_xticklabels([ARCH_LABEL[a] for a in ARCHS], rotation=0, fontsize=7.5)
    ax.set_yticks(range(len(TASKS)))
    ax.set_yticklabels([TASK_LABEL[t] for t in TASKS], fontsize=7.5)
    ax.set_title(ds)
    ax.set_xticks(np.arange(-0.5, len(ARCHS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TASKS)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for i, t in enumerate(TASKS):
        ca = chosen_arch(sel, t)
        if ca is None:
            continue
        j = ARCHS.index(ca)
        ax.add_patch(Rectangle((j - 0.46, i - 0.44), 0.92, 0.88, fill=False,
                               edgecolor="black", lw=1.6))
    return im


def fig_b(s, sel, mode, vmax, name, caption, captions):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
    for ax, ds in zip(axes, DATASETS):
        im = heatmap(ax, s, ds, mode, vmax, sel)
    axes[1].tick_params(axis="y", labelleft=False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("ΔPSNR vs Swin base (dB)")
    fig.suptitle(("B1  Gain heatmap (ΔPSNR, bold = row max, outline = RS choice)"
                  if mode == "delta" else
                  "B2  Absolute PSNR (same colour = ΔPSNR; outline = RS choice)"),
                 fontsize=9)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    captions.append((name, caption))
    print("wrote", name)


def fig_seeds(s, captions):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        for i, t in enumerate(TASKS):
            for j, a in enumerate(ARCHS[1:], start=1):
                key = f"{t}|{'GCM' if j == 1 else 'OCAB'}_minus_A0|{ds}"
                c = s["cells"].get(key)
                if not c or c.get("delta_psnr") is None:
                    continue
                ys = c["seed_deltas"]
                x = i * 2.0 + (j - 1) * 0.55
                ax.scatter([x] * len(ys), ys, s=12,
                           color="#4477AA" if j == 1 else "#228833", zorder=3)
                lo, hi = c["ci95"]
                ax.plot([x + 0.18] * 2, [lo, hi], color="#555555", lw=1.0)
                ax.scatter([x + 0.18], [c["delta_psnr"]], marker="_", s=80,
                           color="black", zorder=4)
        ax.axhline(0, color="#999999", lw=0.7, ls=":")
        ax.set_xticks([i * 2.0 + 0.275 for i in range(len(TASKS))])
        ax.set_xticklabels([TASK_LABEL[t] for t in TASKS], rotation=15, fontsize=7)
        ax.set_title(ds)
        ax.set_ylabel("ΔPSNR vs Swin base (dB)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color="#4477AA", label="GCM seeds"),
                        Line2D([], [], marker="o", ls="", color="#228833", label="OCAB seeds"),
                        Line2D([], [], marker="_", ls="", color="black", label="mean"),
                        Line2D([], [], color="#555555", label="image bootstrap 95% CI")],
               loc="lower center", ncol=4, frameon=False, fontsize=6.5)
    fig.suptitle("B1 seed points  All three seeds and paired image-bootstrap intervals", fontsize=9)
    fig.savefig(FIG / "B1_seed_points.pdf")
    fig.savefig(FIG / "B1_seed_points.png", dpi=300)
    plt.close(fig)
    captions.append(("B1_seed_points",
                     "B1 (supplementary). Per-seed ΔPSNR against the plain-Swin base for the "
                     "GCM and OCAB modules in every task and dataset (points = seeds 42/43/44; "
                     "black dash = seed mean; grey bar = paired image-bootstrap 95% interval, "
                     "B=1000, images resampled with seeds averaged per image). Intervals are "
                     "estimates under only three training repetitions."))
    print("wrote B1_seed_points")


def fig_intervention(sel, captions):
    names = list(sel["intervention"].keys())
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    z = np.zeros((len(names), len(ARCHS)))
    for i, n in enumerate(names):
        a = sel["intervention"][n]["arch"]
        j = 2 if a.get("attention_type") == "ocab" else (1 if a.get("use_gcm") else 0)
        z[i, j] = 1.0
    ax.imshow(z, cmap="Greens", vmin=0, vmax=1.2, aspect="auto")
    for i in range(len(names)):
        for j in range(len(ARCHS)):
            if z[i, j] > 0:
                ax.add_patch(Rectangle((j - 0.45, i - 0.42), 0.9, 0.84,
                                       fill=False, edgecolor="black", lw=1.2))
    ax.set_xticks(range(len(ARCHS)))
    ax.set_xticklabels([ARCH_LABEL[a] for a in ARCHS], fontsize=7.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xticks(np.arange(-0.5, len(ARCHS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    ax.set_title("B2-input  Deterministic selector output under controlled diagnosis bundles")
    fig.savefig(FIG / "B2_selector_intervention.pdf")
    fig.savefig(FIG / "B2_selector_intervention.png", dpi=300)
    plt.close(fig)
    captions.append(("B2_selector_intervention",
                     "B2-input. Output of the frozen rule selector (`rs_for`) when the diagnosis "
                     "package is replaced by controlled bundles. Each row is one self-consistent "
                     "bundle (operators, signal evidence, order and confidence held together); "
                     "the outlined column is the deterministic architecture choice. This isolates "
                     "whether the degradation evidence changes the module choice; the real "
                     "support-diagnosis replay is shown by the outlines in B1/B2. Evidence level: "
                     "codified rule implementation, not an LLM-agent replay."))
    print("wrote B2_selector_intervention")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    s, sel = load()
    captions = []
    deltas = [abs(c["delta_psnr"]) for c in s["cells"].values()
              if c.get("delta_psnr") is not None]
    vmax = float(np.ceil(max(deltas) * 2) / 2) if deltas else 1.0
    b1cap = ("B1. Gain heatmap for the controlled matrix (3 tasks x 3 architectures x 3 "
             "seeds; last-step checkpoints; fixed test LQ, DIV2K 100 and LSDIR 250). Cell "
             "text is ΔPSNR of the module against the plain-Swin+SimpleGate base A0, averaged "
             "over seeds; the colour scale is zero-centred and fixed across both datasets "
             "(±%.1f dB). Bold marks the row maximum. Grey hatched cells labelled `fail` are "
             "GCM runs whose last-step checkpoint or inference is non-finite (5 of 9 GCM runs "
             "diverged at lr 5e-4 under the fixed 2-epoch protocol; see summary.md); they are "
             "excluded from means. The black outline marks the architecture chosen by the frozen "
             "rule selector from the real support diagnosis of that task; rows are the actual "
             "evaluated tasks. The plain-Swin base and SimpleGate are shared by every column." % vmax)
    b2cap = ("B2. Same matrix and identical ΔPSNR colour scale as B1, but each cell shows the "
             "absolute PSNR (dB). Numbers and colours encode different quantities; use the "
             "colour for gains and the text for absolute levels. Bold marks the row maximum; "
             "the outline marks the RS choice from the real support diagnosis. No per-row "
             "colour stretching is applied. Grey `fail` cells are non-finite GCM runs "
             "(5 of 9 GCM runs diverged); GCM cells are averaged over the surviving seeds "
             "(1/3 contrast, 3/3 motion, 0/3 JPEG-only), so their intervals are weak or "
             "undefined.")
    fig_b(s, sel, "delta", vmax, "B1_gain_heatmap", b1cap, captions)
    fig_b(s, sel, "psnr", vmax, "B2_absolute_psnr", b2cap, captions)
    fig_seeds(s, captions)
    fig_intervention(sel, captions)
    path = FIG / "figure_index_exp2.md"
    lines = ["# Figure index — Experiment 2 (RS module matrix)", "",
             "Controlled matrix: 3 tasks x 3 architectures x 3 seeds; fixed test LQ "
             "(DIV2K valid 100 + LSDIR val 250 per task); last-step checkpoints. "
             "Selector replay uses the frozen codified `rs_for` entry on the real task "
             "support diagnosis plus controlled diagnosis-input bundles (no GT input to "
             "the selector).", "", "| Figure | PDF | PNG |", "|---|---|---|"]
    for name, _ in captions:
        lines.append(f"| {name} | [{name}.pdf]({name}.pdf) | [{name}.png]({name}.png) |")
    lines.append("")
    for name, cap in captions:
        lines += [f"## {name}", "", cap, ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print("wrote figure_index_exp2.md")


if __name__ == "__main__":
    main()
