#!/usr/bin/env python3
"""Experiment 1 MMD analysis: candidate simulation vs GT LQ distributions.

Reads gt_features.jsonl + features_long.jsonl, locks standardization and RBF
bandwidth on the GT reference sample, computes MMD^2 per unique pipeline,
paired image bootstrap intervals, and per-seed spread for random pipelines.
Writes mmd_summary.json and mmd_timeline.csv.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP1 = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/exp1"
FEATURES = ["bright_shift", "log_grad_ratio", "log_var_ratio",
            "resid_intensity_corr", "block_boundary"]
B_BOOT = 1000
BOOT_SEED = 20261208


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def feature_matrix(rows):
    arr = np.array([[r["features"][f] for f in FEATURES] for r in rows], dtype=np.float64)
    return sanitize(arr)


CORR_IDX = FEATURES.index("resid_intensity_corr")


def sanitize(arr):
    # config correlation is undefined when either side is constant; defined fallback = 0
    arr[:, CORR_IDX] = np.nan_to_num(arr[:, CORR_IDX], nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def rbf_kernel(x, y, sigma):
    d2 = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma * sigma))


def mmd2_from_kernels(kxx, kyy, kxy):
    return float(kxx.mean() + kyy.mean() - 2 * kxy.mean())


def main():
    gt_rows = load_jsonl(EXP1 / "gt_features.jsonl")
    cand_rows = load_jsonl(EXP1 / "features_long.jsonl")
    gt_rows.sort(key=lambda r: (r["dataset"], r["image_id"]))
    keys = [(r["dataset"], r["image_id"]) for r in gt_rows]
    n = len(keys)
    assert n == 336, n

    # aggregate candidate features per (hash, dataset, image): mean over salts
    per = defaultdict(dict)
    per_seed = defaultdict(lambda: defaultdict(dict))
    meta = {}
    key_set = set(keys)
    for r in cand_rows:
        k = (r["dataset"], r["image_id"])
        assert k in key_set, k
        ph = r["pipeline_hash"]
        meta[ph] = {"pipeline_compact": r["pipeline_compact"]}
        per[ph].setdefault(k, []).append([r["features"][f] for f in FEATURES])
        per_seed[ph][r["salt"]][k] = [r["features"][f] for f in FEATURES]

    gt_raw = feature_matrix(gt_rows)
    mu = gt_raw.mean(axis=0)
    sd = gt_raw.std(axis=0, ddof=1)
    sd[sd < 1e-12] = 1.0
    z_gt = (gt_raw - mu) / sd

    # bandwidth locked on GT sample: median pairwise distance
    d = np.sqrt(((z_gt[:, None, :] - z_gt[None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(n, k=1)
    sigma = float(np.median(d[iu]))
    if sigma <= 0:
        sigma = 1.0
    k_yy = rbf_kernel(z_gt, z_gt, sigma)

    # per-pipeline standardized features (image order fixed)
    def stack(ph):
        arr = np.zeros((n, len(FEATURES)), dtype=np.float64)
        for i, k in enumerate(keys):
            arr[i] = np.mean(per[ph][k], axis=0)
        return (sanitize(arr) - mu) / sd

    kernels = {}
    zs = {}
    for ph in per:
        z = stack(ph)
        zs[ph] = z
        kernels[ph] = (rbf_kernel(z, z, sigma), rbf_kernel(z, z_gt, sigma))

    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, n, size=(B_BOOT, n))

    # shared GT term per bootstrap replicate
    kyy_boot = np.empty(B_BOOT)
    for b in range(B_BOOT):
        I = boot_idx[b]
        kyy_boot[b] = k_yy[np.ix_(I, I)].mean()

    def boot_mmd(ph):
        kxx, kxy = kernels[ph]
        out = np.empty(B_BOOT)
        for b in range(B_BOOT):
            I = boot_idx[b]
            out[b] = kxx[np.ix_(I, I)].mean() + kyy_boot[b] - 2 * kxy[np.ix_(I, I)].mean()
        return out

    boot = {ph: boot_mmd(ph) for ph in per}

    def point_mmd(ph):
        kxx, kxy = kernels[ph]
        return float(mmd2_from_kernels(kxx, k_yy, kxy))

    # per-seed MMD (random pipelines only): each salt as a separate realization
    seed_mmd = {}
    for ph in per:
        salts = sorted(per_seed[ph])
        if len(salts) <= 1:
            continue
        vals = []
        for salt in salts:
            arr = np.array([per_seed[ph][salt][k] for k in keys], dtype=np.float64)
            z = (sanitize(arr) - mu) / sd
            vals.append(mmd2_from_kernels(rbf_kernel(z, z, sigma), k_yy,
                                          rbf_kernel(z, z_gt, sigma)))
        seed_mmd[ph] = vals

    # states from dc_state_updates
    states = {s["outer_round"]: s for s in load_jsonl(EXP1 / "dc_state_updates.jsonl")}
    state_rounds = ["R0", "R1", "R2"]
    state_ph = {r: states[r]["pipeline_hash"] for r in state_rounds}

    # timeline from candidate events
    events = load_jsonl(EXP1 / "candidate_events.jsonl")
    timeline = []
    for e in events:
        ph = e["pipeline_hash"]
        vals = boot[ph]
        timeline.append({
            "event_idx": e["event_idx"], "outer_round": e["outer_round"],
            "pipeline_hash": ph, "pipeline_compact": e["pipeline_compact"],
            "mode": e["mode"], "decision": e["decision"],
            "round_end_retained": e["round_end_retained"],
            "final_dc_of_run": e["final_dc_of_run"],
            "mmd2": point_mmd(ph),
            "mmd2_ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "seed_mmd2": seed_mmd.get(ph),
        })

    ph_initial = state_ph["R0"]
    ph_mid = state_ph["R1"]
    ph_final = state_ph["R2"]

    def delta(a, b):
        v = boot[a] - boot[b]
        point = point_mmd(a) - point_mmd(b)
        return {"delta_mmd2": point,
                "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                "p_delta_negative": float((v < 0).mean())}

    summary = {
        "n_images": n,
        "n_unique_pipelines": len(per),
        "features": FEATURES,
        "standardization": {f: {"mean": float(mu[i]), "std": float(sd[i])}
                            for i, f in enumerate(FEATURES)},
        "rbf": {"bandwidth_sigma": sigma,
                "bandwidth_rule": "median pairwise Euclidean distance of standardized GT features"},
        "bootstrap": {"resamples": B_BOOT, "seed": BOOT_SEED,
                      "unit": "image (paired; seeds averaged per image before resampling)"},
        "gt_self_mmd2": float(mmd2_from_kernels(k_yy, k_yy, k_yy)),
        "gt_vs_independent_gt": 0.0,
        "gt_vs_independent_gt_note": "GT pipeline is deterministic; independent replay identical",
        "states": {},
        "delta_vs_initial": {},
        "timeline_csv": str((EXP1 / "mmd_timeline.csv").relative_to(ROOT)),
        "plot_reference": "GT LQ union initial retained R0 DC (both fixed before candidate replay)",
        "plot_ranges": {},
        "bins": {},
    }
    ref_raw = np.vstack([gt_raw, zs[state_ph["R0"]] * sd + mu])
    lb = np.percentile(ref_raw[:, 0], [0.5, 99.5])
    lg = np.percentile(ref_raw[:, 1], [0.5, 99.5])
    summary["plot_ranges"]["bright_shift"] = [float(lb[0] - 5), float(lb[1] + 5)]
    summary["plot_ranges"]["log_grad_ratio"] = [float(lg[0] - 0.1), float(lg[1] + 0.1)]
    summary["bins"]["bright_shift"] = np.linspace(lb[0] - 3, lb[1] + 3, 41).tolist()
    summary["bins"]["log_grad_ratio"] = np.linspace(lg[0] - 0.05, lg[1] + 0.05, 41).tolist()

    for r in state_rounds:
        ph = state_ph[r]
        vals = boot[ph]
        summary["states"][r] = {
            "pipeline_hash": ph,
            "pipeline_compact": states[r]["pipeline_compact"],
            "mmd2": point_mmd(ph),
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "seed_mmd2": seed_mmd.get(ph),
            "changed": states[r]["changed"],
            "gt_psnr_db": states[r].get("gt_psnr_db"),
        }
    summary["delta_vs_initial"]["R1_minus_R0"] = delta(ph_mid, ph_initial)
    summary["delta_vs_initial"]["R2_minus_R0"] = delta(ph_final, ph_initial)
    summary["delta_vs_initial"]["R2_minus_R1"] = delta(ph_final, ph_mid)
    gt_compact = json.load(open(EXP1 / "replay_manifest.json"))["gt_pipeline_compact"]
    gt_ph = next(ph for ph in per if meta[ph]["pipeline_compact"] == gt_compact)
    summary["delta_vs_initial"]["gt_pipeline_minus_R0"] = delta(gt_ph, ph_initial)

    with open(EXP1 / "mmd_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(EXP1 / "mmd_timeline.csv", "w", encoding="utf-8") as f:
        f.write("event_idx,outer_round,pipeline_hash,pipeline_compact,mode,decision,"
                "round_end_retained,final_dc_of_run,mmd2,ci_lo,ci_hi,seed_mmd2\n")
        for t in timeline:
            seedtxt = "|".join(f"{v:.6f}" for v in t["seed_mmd2"]) if t["seed_mmd2"] else ""
            f.write(f'{t["event_idx"]},{t["outer_round"]},{t["pipeline_hash"]},'
                    f'"{t["pipeline_compact"]}",{t["mode"]},{t["decision"]},'
                    f'{int(t["round_end_retained"])},{int(t["final_dc_of_run"])},'
                    f'{t["mmd2"]:.6f},{t["mmd2_ci95"][0]:.6f},{t["mmd2_ci95"][1]:.6f},{seedtxt}\n')

    # store per-image standardized features for plotting
    np.savez(EXP1 / "features_standardized.npz",
             keys=np.array([f"{d}/{i}" for d, i in keys]),
             z_gt=z_gt,
             hashes=np.array(list(zs.keys())),
             Z=np.stack([zs[ph] for ph in zs]),
             raw_gt=gt_raw,
             mu=mu, sd=sd)
    print(f"pipelines {len(per)}; sigma {sigma:.4f}")
    for r in state_rounds:
        s = summary["states"][r]
        print(f'{r} {s["pipeline_compact"]}: MMD2 {s["mmd2"]:.6f} '
              f'CI {s["ci95"][0]:.6f},{s["ci95"][1]:.6f} seed {s["seed_mmd2"]}')
    for k, v in summary["delta_vs_initial"].items():
        print(f'{k}: {v["delta_mmd2"]:+.6f} CI {v["ci95"][0]:+.6f},{v["ci95"][1]:+.6f}')


if __name__ == "__main__":
    main()
