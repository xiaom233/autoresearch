#!/usr/bin/env python3
"""Experiment 1 figures A1-A5 (blind_0014 DC/CLR distribution replay).

Reads the frozen event/state tables, per-image features and MMD summary and
writes vector PDF + 300 dpi PNG versions plus figure_index.md.

Run with an interpreter that has matplotlib:
  /data/zyli/venv310/bin/python3 plot_dcclrrs_exp1.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[2]
EXP1 = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/exp1"
FIG = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/figures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))

from replay_dcclrrs_exp1 import apply_pipeline, seed_all, stable_seed  # noqa: E402

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
C = {"R0": "#4477AA", "R1": "#EE7733", "R2": "#228833",
     "gt": "#777777", "fail": "#BBBBBB"}
FEAT_IDX = {"bright": 0, "grad": 1}


def load():
    summ = json.load(open(EXP1 / "mmd_summary.json"))
    npz = np.load(EXP1 / "features_standardized.npz", allow_pickle=True)
    keys = list(npz["keys"])
    z_gt = npz["z_gt"]
    mu, sd = npz["mu"], npz["sd"]
    hashes = list(npz["hashes"])
    Z = {h: npz["Z"][i] for i, h in enumerate(hashes)}
    raw_gt = npz["raw_gt"]
    tl = []
    with open(EXP1 / "mmd_timeline.csv", newline="") as f:
        for parts in list(csv.reader(f))[1:]:
            tl.append({
                "event_idx": int(parts[0]), "outer_round": parts[1],
                "pipeline_hash": parts[2], "pipeline_compact": parts[3],
                "mode": parts[4], "decision": parts[5],
                "round_end_retained": parts[6] == "1", "final_dc_of_run": parts[7] == "1",
                "mmd2": float(parts[8]), "ci_lo": float(parts[9]), "ci_hi": float(parts[10]),
                "seed_mmd2": [float(x) for x in parts[11].split("|")] if len(parts) > 11 and parts[11] else [],
            })
    states = [json.loads(l) for l in open(EXP1 / "dc_state_updates.jsonl")]
    events = [json.loads(l) for l in open(EXP1 / "candidate_events.jsonl")]
    manifest = json.load(open(EXP1 / "replay_manifest.json"))
    return summ, keys, z_gt, mu, sd, Z, raw_gt, tl, states, events, manifest


def raw_xy(z, mu, sd):
    raw = z * sd + mu
    return raw[:, FEAT_IDX["bright"]], raw[:, FEAT_IDX["grad"]]


def kde_contour(ax, x, y, xlim, ylim, color, levels=(0.2, 0.5, 0.8), n=90, lw=0.9, ls="-"):
    pts = np.vstack([x, y])
    kde = gaussian_kde(pts)
    xx, yy = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(n, n)
    zz = zz / zz.max()
    cs = ax.contour(xx, yy, zz, levels=levels, colors=[color], linewidths=lw, linestyles=ls)
    return cs


def save(fig, name, captions, caption):
    pdf = FIG / f"{name}.pdf"
    png = FIG / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    captions.append((name, caption))
    print("wrote", pdf.relative_to(ROOT), png.relative_to(ROOT))


def fig_a1(summ, states, Z, raw_gt, mu, sd, captions):
    xlim = summ["plot_ranges"]["bright_shift"]
    ylim = summ["plot_ranges"]["log_grad_ratio"]
    gx, gy = raw_gt[:, 0], raw_gt[:, 1]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharex=True, sharey=True)
    for ax, st in zip(axes, states[:3]):
        r = st["outer_round"]
        z = Z[st["pipeline_hash"]]
        x, y = raw_xy(z, mu, sd)
        kde_contour(ax, gx, gy, xlim, ylim, C["gt"], lw=1.0)
        ax.scatter(x, y, s=4, alpha=0.35, color=C[r], linewidths=0)
        mmd = summ["states"][r]["mmd2"]
        ax.set_title(f"{r} retained DC  (event {st['round_end_selected_event']})\n"
                     f"MMD$^2$ = {mmd:.4f}", fontsize=8)
        ax.text(0.98, 0.03, st["pipeline_compact"], transform=ax.transAxes,
                ha="right", va="bottom", fontsize=5.2, color=C[r],
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.8))
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("mean brightness shift  (Y$_{LQ}$ - Y$_{HQ}$)")
    axes[0].set_ylabel("log gradient ratio")
    fig.suptitle("A1  Three retained DC states vs the GT distribution (grey contour)",
                 fontsize=9, y=1.04)
    save(fig, "A1_retained_states_scatter",
         captions,
         "A1. Replayed candidate distributions for the three retained DC states of "
         "blind_0014 (historical exp41 preview chain). Each panel uses the same 336 "
         "held-out images (86 DIV2K + 250 LSDIR; support and JPEG-calibration images "
         "excluded), the same axes and 336 simulated points. The grey contour is the "
         "GT LQ distribution (brightness_brighten_shfit_HSV:3 + compression_jpeg:2); "
         "colored points are simulations of the retained pipeline. MMD$^2$ is the "
         "standardised RBF distance to the GT sample (image-equal, bandwidth locked on "
         "GT). Random glass-blur pipelines use three fixed replay seeds averaged per "
         "image before plotting.")


def fig_a2(summ, states, tl, Z, raw_gt, mu, sd, captions):
    xlim = summ["plot_ranges"]["bright_shift"]
    ylim = summ["plot_ranges"]["log_grad_ratio"]
    gx, gy = raw_gt[:, 0], raw_gt[:, 1]
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.42)
    ax = fig.add_subplot(gs[0])
    kde_contour(ax, gx, gy, xlim, ylim, C["gt"], lw=1.0)
    for st in states[:3]:
        r = st["outer_round"]
        z = Z[st["pipeline_hash"]]
        x, y = raw_xy(z, mu, sd)
        kde_contour(ax, x, y, xlim, ylim, C[r], lw=1.0, ls="--" if r != "R2" else "-")
        ax.scatter(np.median(x), np.median(y), marker="X", s=28, color=C[r],
                   edgecolor="white", linewidths=0.5, zorder=5)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("mean brightness shift  (Y$_{LQ}$ - Y$_{HQ}$)")
    ax.set_ylabel("log gradient ratio")
    ax.set_title("A2a  GT and retained-state contours (grey = GT; blue/orange/green = R0/R1/R2)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], color=C["gt"], label="GT"),
        Line2D([], [], color=C["R0"], ls="--", label="R0 retained"),
        Line2D([], [], color=C["R1"], ls="--", label="R1 retained"),
        Line2D([], [], color=C["R2"], ls="-", label="R2 retained"),
    ], loc="upper right", frameon=False)

    ax2 = fig.add_subplot(gs[1])
    xs = [t["event_idx"] for t in tl]
    ys = [t["mmd2"] for t in tl]
    markers = {"REJECT": "o", "TRY_ALTERNATIVE": "^", "ADJUST_SEVERITY": "s",
               "ACCEPT": "o"}
    for t in tl:
        lo, hi = t["ci_lo"], t["ci_hi"]
        ax2.plot([t["event_idx"]] * 2, [lo, hi], color="#CCCCCC", lw=0.6, zorder=1)
        if t["seed_mmd2"]:
            ax2.plot([t["event_idx"]] * 2, [min(t["seed_mmd2"]), max(t["seed_mmd2"])],
                     color=C[t["outer_round"]], alpha=0.35, lw=1.2, zorder=2)
        open_marker = t["decision"] == "REJECT"
        ax2.scatter(t["event_idx"], t["mmd2"], s=14, marker=markers.get(t["decision"], "o"),
                    facecolor="white" if open_marker else C[t["outer_round"]],
                    edgecolor=C[t["outer_round"]], linewidths=0.7, zorder=3)
        if t["round_end_retained"] or t["final_dc_of_run"]:
            ax2.scatter(t["event_idx"], t["mmd2"], s=70, marker="*",
                        facecolor=C[t["outer_round"]], edgecolor="black", linewidths=0.5,
                        zorder=4)
    ax2.axvline(24.5, color="#999999", ls="--", lw=0.8)
    ax2.axvline(28.5, color="#999999", ls="--", lw=0.8)
    ax2.text(24.5, ax2.get_ylim()[1], " CLR R0→R1", fontsize=6, va="top", ha="left")
    ax2.text(28.5, ax2.get_ylim()[1], " CLR R1→R2", fontsize=6, va="top", ha="left")
    ax2.axhline(0.0, color="#DDDDDD", lw=0.8, ls=":")
    ax2.set_xlabel("candidate verification order (event index)")
    ax2.set_ylabel("MMD$^2$ vs GT")
    ax2.set_title("A2b  All 42 verification events (bars: image bootstrap 95% CI; "
                  "thin bars: replay-seed range)")
    ax2.set_xlim(0, 43)
    save(fig, "A2_contours_and_distance_timeline",
         captions,
         "A2. Top: GT contour (grey) overlaid with the KDE contours of the initial, "
         "intermediate and final retained DC simulations (336 held-out images each). "
         "Bottom: MMD$^2$ of every one of the 42 verification events in original "
         "chronological order. Filled markers are accepted or explored candidates, "
         "open markers are rejected candidates, triangles are TRY_ALTERNATIVE and "
         "squares ADJUST_SEVERITY; stars mark the round-end retained pipelines. Grey "
         "vertical bars are paired image-bootstrap 95% intervals (B=1000); thin "
         "colored bars show the spread over the three fixed replay seeds for random "
         "glass-blur pipelines. Dashed vertical lines mark the CLR feedback boundaries "
         "R0→R1 and R1→R2. The GT pipeline is deterministic, so the GT-vs-independent-"
         "GT reference fluctuation is zero. Event 39 (PSNR=inf against the actual GT "
         "image) and event 42 (SIGNAL re-verification) share the final pipeline and "
         "hence the same MMD$^2$.")


def _hist_panels(tl, summ, feat, key):
    edges = np.array(summ["bins"][key])
    return edges


def fig_a34(summ, states, tl, Z, mu, sd, raw_gt, captions, with_raw):
    fig = plt.figure(figsize=(7.2, 5.3))
    if with_raw:
        gs = fig.add_gridspec(2, 2, width_ratios=[3.4, 1.4], hspace=0.34, wspace=0.16)
    else:
        gs = fig.add_gridspec(2, 1, hspace=0.30)
    feats = [("bright_shift", "Brightness shift (Y$_{LQ}$-Y$_{HQ}$)"),
             ("log_grad_ratio", "Log gradient ratio")]
    adopted = sorted({t["event_idx"] for t in tl if t["round_end_retained"] or t["final_dc_of_run"]})
    for row, (key, label) in enumerate(feats):
        edges = np.array(summ["bins"][key])
        centers = 0.5 * (edges[:-1] + edges[1:])
        p_gt, _ = np.histogram(raw_gt[:, FEAT_IDX["bright" if key == "bright_shift" else "grad"]],
                               bins=edges, density=False)
        p_gt = p_gt / p_gt.sum()
        diffs = []
        hists = []
        for t in tl:
            z = Z[t["pipeline_hash"]]
            raw = z * sd + mu
            p, _ = np.histogram(raw[:, FEAT_IDX["bright" if key == "bright_shift" else "grad"]],
                                bins=edges, density=False)
            if p.sum() == 0:
                diffs.append(np.full_like(p_gt, np.nan))
                hists.append(np.zeros_like(p_gt))
            else:
                p = p / p.sum()
                hists.append(p)
                diffs.append(p - p_gt)
        diffs = np.array(diffs).T  # bins x events
        hists = np.array(hists)
        vmax = max(np.nanmax(np.abs(diffs)), 1e-9)
        ax = fig.add_subplot(gs[row, 0] if with_raw else gs[row])
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#DDDDDD")
        im = ax.imshow(np.ma.masked_invalid(diffs), origin="lower", aspect="auto",
                       cmap=cmap, vmin=-vmax, vmax=vmax,
                       extent=[0.5, len(tl) + 0.5, edges[0], edges[-1]])
        for e in adopted:
            ax.add_patch(Rectangle((e - 0.45, edges[0]), 0.9, edges[-1] - edges[0],
                                   fill=False, edgecolor="black", lw=0.8))
        ax.axvline(24.5, color="#888888", ls="--", lw=0.7)
        ax.axvline(28.5, color="#888888", ls="--", lw=0.7)
        ax.set_ylabel(label)
        ax.set_xlim(0.5, len(tl) + 0.5)
        if row == 1:
            ax.set_xlabel("candidate verification order (event index)")
        else:
            ax.set_xticklabels([])
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04)
        cb.set_label("P$_{sim}$ - P$_{GT}$", fontsize=6)
        cb.ax.tick_params(labelsize=6)
        if with_raw:
            axr = fig.add_subplot(gs[row, 1], sharey=ax)
            gt_s = gaussian_filter1d(p_gt, 1.0)
            gt_s = gt_s / gt_s.sum()
            axr.step(gt_s, centers, color=C["gt"], lw=1.0, where="mid", label="GT")
            for st in states[:3]:
                r = st["outer_round"]
                z = Z[st["pipeline_hash"]]
                raw = z * sd + mu
                p, _ = np.histogram(
                    raw[:, FEAT_IDX["bright" if key == "bright_shift" else "grad"]],
                    bins=edges, density=False)
                p = p / p.sum()
                p = gaussian_filter1d(p, 1.0)
                p = p / p.sum()
                axr.step(p, centers, color=C[r], lw=1.0, where="mid", label=r)
            axr.set_xlabel("probability mass")
            axr.set_xlim(left=0)
            axr.tick_params(axis="y", left=False, labelleft=False)
            if row == 0:
                axr.legend(loc="upper right", frameon=False, fontsize=6)
            axr.set_title("marginals", fontsize=7)
    title = ("A4  Difference heatmaps with raw marginal distributions" if with_raw
             else "A3  Simulated-minus-GT probability-mass difference")
    fig.suptitle(title, fontsize=9)
    if with_raw:
        cap = ("A4. Same two difference heatmaps as A3 (x: verification event order; "
               "y: fixed feature bins locked from GT and initial-R0 references; "
               "colour: simulated probability mass minus GT mass, symmetric scale "
               "fixed per feature), with aligned marginal "
               "distributions on the right: grey = GT, blue/orange/green = initial, "
               "intermediate and final retained DC simulations. All curves use the "
               "same bins, normalisation and Gaussian smoothing (sigma = 1 bin); "
               "336 held-out images, seed-averaged for random pipelines.")
        name = "A4_diff_heatmaps_with_marginals"
    else:
        cap = ("A3. Distribution difference heatmaps for brightness shift (top) and "
               "log gradient ratio (bottom). Columns are the 42 verification events in "
               "original order; rows are fixed feature bins locked from the GT and "
               "initial-R0 reference samples (both fixed before candidate replay). "
               "Colour is P$_{sim}$ - P$_{GT}$ per bin with a symmetric scale fixed "
               "across all events for each feature; black outlines mark the retained-DC "
               "events (24, 28, 39/42); dashed lines mark the CLR feedback boundaries. "
               "Grey columns mark candidates with no mass inside the locked bins. 336 "
               "held-out images per event.")
        name = "A3_diff_heatmaps"
    save(fig, name, captions, cap)


def fig_a5(summ, states, captions, manifest):
    ds = "DIV2K"
    img = "0811"
    hq_path = EXP1 / "cache/hq_crops" / ds / f"{img}.png"
    gt_path = EXP1 / "cache/gt_lq_crops" / ds / f"{img}.png"
    if not hq_path.exists():
        print("case image missing, skip A5"); return
    hq = np.array(plt.imread(hq_path))
    gt = np.array(plt.imread(gt_path))
    if hq.dtype != np.uint8:
        hq = (hq * 255).astype(np.uint8)
        gt = (gt * 255).astype(np.uint8)
    imgs = {"GT": gt}
    for st in states[:3]:
        seed_all(stable_seed("blind_0014", f"{ds}/{img}", "test-lq-v1", "v1"))
        imgs[st["outer_round"]] = apply_pipeline(hq.copy(), st["pipeline_after"])
    sl = slice(128, 384)
    fig = plt.figure(figsize=(7.2, 3.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.08)
    names = ["GT", "R0", "R1", "R2"]
    colors = {"GT": C["gt"], "R0": C["R0"], "R1": C["R1"], "R2": C["R2"]}
    titles = {"GT": "GT LQ (target pipeline)", "R0": "R0 retained",
              "R1": "R1 retained", "R2": "R2 retained"}
    for j, n in enumerate(names):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(imgs[n][sl, sl])
        ax.set_title(titles[n], fontsize=7.5, color=colors[n] if n != "GT" else "black")
        ax.axis("off")
        if n != "GT":
            ax.text(0.02, 0.02, f"MMD$^2$={summ['states'][n]['mmd2']:.4f}",
                    transform=ax.transAxes, fontsize=6, color="white",
                    bbox=dict(facecolor="black", alpha=0.45, pad=1.5))
    # distributions inside the case crop
    m = 16
    yh = 0.299 * hq[..., 0] + 0.587 * hq[..., 1] + 0.114 * hq[..., 2]
    yh = yh[m:-m, m:-m]
    axb = fig.add_subplot(gs[1, 0:2])
    axg = fig.add_subplot(gs[1, 2:4])
    bins_y = np.linspace(0, 255, 65)
    bins_g = np.linspace(0, 80, 65)
    from replay_dcclrrs_exp1 import sobel_mag
    for n in names:
        x = imgs[n].astype(np.float64)
        y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        y = y[m:-m, m:-m]
        diff = y - yh
        axb.hist(diff.ravel(), bins=bins_y - 127.5, histtype="step", density=True,
                 color=colors[n], lw=1.0, label=n)
        g = sobel_mag(y)
        axg.hist(g.ravel(), bins=bins_g, histtype="step", density=True,
                 color=colors[n], lw=1.0, label=n)
    axb.set_xlabel("Y$_{LQ}$ - Y$_{HQ}$ (case crop)")
    axb.set_ylabel("density")
    axg.set_xlabel("|Sobel Y| (case crop)")
    axg.set_ylabel("density")
    axb.legend(frameon=False, fontsize=6)
    axg.legend(frameon=False, fontsize=6)
    fig.suptitle("A5  Case crop (DIV2K 0811) and brightness/gradient distributions", fontsize=9)
    save(fig, "A5_case_crop",
         captions,
         "A5. Disease-case panel for blind_0014: a fixed 256x256 display crop of "
         "DIV2K valid 0811 (center of the fixed 512x512 replay crop, 8-pixel-block "
         "aligned). From left: GT LQ, replayed initial (R0), intermediate (R1) and "
         "final (R2) retained DC pipelines, labeled with the held-out MMD$^2$. Lower "
         "panels show per-pixel brightness differences and Sobel gradient-magnitude "
         "distributions inside the 480x480 feature region for the same crop. The "
         "cross-scenario distance-trajectory panel is reported separately (pending "
         "DS-1017 replay; see figure index).")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    summ, keys, z_gt, mu, sd, Z, raw_gt, tl, states, events, manifest = load()
    captions = []
    fig_a1(summ, states, Z, raw_gt, mu, sd, captions)
    fig_a2(summ, states, tl, Z, raw_gt, mu, sd, captions)
    fig_a34(summ, states, tl, Z, mu, sd, raw_gt, captions, with_raw=False)
    fig_a34(summ, states, tl, Z, mu, sd, raw_gt, captions, with_raw=True)
    fig_a5(summ, states, captions, manifest)
    lines = ["# Figure index — Experiment 1 (blind_0014 DC/CLR replay)", "",
             "Historical case: exp41 preview chain (`run_id=exp41`), plotted separately "
             "from DS-1017 numbers. Replay set: 86 DIV2K valid + 250 LSDIR val held-out "
             "images (support and JPEG-calibration images 0801–0810 excluded; n=336). "
             "MMD$^2$: standardised RBF, image-equal weights, bandwidth locked on the GT "
             "sample; random glass-blur pipelines use three fixed replay seeds averaged "
             "per image. Plot ranges and feature bins are locked from the GT and initial "
             "retained-R0 reference samples, both fixed before candidate replay. GT "
             "pipeline: brightness_brighten_shfit_HSV:3 + compression_jpeg:2. "
             "Replay validation: the simulator reproduces the original GT degraded image "
             "exactly (max abs diff 0).", "",
             "| Figure | PDF | PNG |", "|---|---|---|"]
    for name, _ in captions:
        lines.append(f"| {name.split('_')[0]} | [{name}.pdf]({name}.pdf) | "
                     f"[{name}.png]({name}.png) |")
    lines.append("")
    for name, cap in captions:
        lines.append(f"## {name}")
        lines.append("")
        lines.append(cap)
        lines.append("")
    (FIG / "figure_index.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote figure_index.md")


if __name__ == "__main__":
    main()
