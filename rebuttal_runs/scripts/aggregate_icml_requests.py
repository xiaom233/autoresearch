#!/usr/bin/env python3
"""Aggregate the ICML server-request experiments on the canonical fixed LQ."""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REQ = ROOT / "rebuttal_runs/ICML_SERVER_REQUESTS"
SCEN = [f"blind_{i:04d}" for i in range(1, 25)]


def load(prefix):
    rows = []
    for f in glob.glob(str(REQ / "eval" / f"{prefix}_gpu*.jsonl")):
        rows.extend(json.loads(l) for l in open(f))
    return rows


def group_tag(r):
    rid = r.get("run", "")
    for t in ("rep1", "rep2", "rep3", "setA", "setB", "setC"):
        if t in rid:
            return t
    return "nonllm" if "NonLLM" in rid else rid


def means(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["scenario_id"], r["dataset"])].append(
            (r["psnr_rgb"], r["ssim_rgb"], r["lpips_vgg"]))
    return {k: np.mean(v, axis=0) for k, v in by.items()}


def macro(per, ds):
    vals = [v for (s, d), v in per.items() if d == ds]
    return np.mean(vals, axis=0) if vals else None


def delta_paired(a_rows, b_rows):
    A, B = means(a_rows), means(b_rows)
    common = sorted(set(A) & set(B))
    out = {}
    for ds in ("DIV2K", "LSDIR"):
        v = np.array([A[k] - B[k] for k in common if k[1] == ds])
        if await_ok(v):
            out[ds] = {"n": len(v), "delta_mean": v.mean(0).tolist(),
                       "delta_scene_sd": v.std(0, ddof=1).tolist()}
    return out


def await_ok(v):
    return len(v) > 0


def main():
    summary = {}
    # Robustness six runs on canonical LQ
    rob = load("robustness")
    bygrp = defaultdict(list)
    for r in rob:
        bygrp[group_tag(r)].append(r)
    rob_out = {"groups": {}, "within": {}}
    for t, rows in sorted(bygrp.items()):
        per = means(rows)
        rob_out["groups"][t] = {
            "DIV2K": macro(per, "DIV2K").tolist() if macro(per, "DIV2K") is not None else None,
            "LSDIR": macro(per, "LSDIR").tolist() if macro(per, "LSDIR") is not None else None,
            "n_scenes": len({s for s, _ in per})}
    for tags in (["rep1", "rep2", "rep3"], ["setA", "setB", "setC"]):
        if not all(t in bygrp for t in tags):
            continue
        for ds in ("DIV2K", "LSDIR"):
            arr = []
            for s in SCEN:
                vals = []
                for t in tags:
                    per = means(bygrp[t])
                    vals.append(per.get((s, ds), [np.nan] * 3)[0])
                if not any(np.isnan(vals)):
                    arr.append(vals)
            arr = np.array(arr)
            rob_out["within"][f"{'-'.join(tags)}|{ds}"] = {
                "n": len(arr), "mean_psnr": arr.mean(0).tolist(),
                "scene_sd": arr.std(0, ddof=1).tolist(),
                "max_range": (arr.max(0) - arr.min(0)).tolist()}
    summary["robustness_six_runs"] = rob_out

    # GT chain vs predicted D
    gt = load("gt_chain")
    d = load("D_predicted")
    if gt and d:
        summary["GT_vs_predicted"] = {
            "GT": {"DIV2K": macro(means(gt), "DIV2K").tolist(),
                   "LSDIR": macro(means(gt), "LSDIR").tolist()},
            "D_predicted": {"DIV2K": macro(means(d), "DIV2K").tolist(),
                            "LSDIR": macro(means(d), "LSDIR").tolist()},
            "paired_GT_minus_D": delta_paired(gt, d),
        }

    # N2N zero-shot vs ft
    z = load("n2n_zero_shot")
    ft = load("n2n_ft")
    if z and ft:
        summary["N2N"] = {
            "zero_shot": {"DIV2K": macro(means(z), "DIV2K").tolist(),
                          "LSDIR": macro(means(z), "LSDIR").tolist()},
            "five_LQ_ft": {"DIV2K": macro(means(ft), "DIV2K").tolist(),
                           "LSDIR": macro(means(ft), "LSDIR").tolist()},
            "paired_ft_minus_zero": delta_paired(ft, z),
        }

    # LLM setA vs non-LLM controller
    nonllm = load("nonllm")
    if nonllm and bygrp.get("setA"):
        summary["LLM_vs_nonLLM"] = {
            "LLM_setA": {"DIV2K": macro(means(bygrp["setA"]), "DIV2K").tolist(),
                         "LSDIR": macro(means(bygrp["setA"]), "LSDIR").tolist()},
            "nonLLM": {"DIV2K": macro(means(nonllm), "DIV2K").tolist(),
                       "LSDIR": macro(means(nonllm), "LSDIR").tolist()},
            "paired_nonLLM_minus_LLM": delta_paired(nonllm, bygrp["setA"]),
        }
        # candidate counts
        llm_counts = []
        for i in range(1, 25):
            p = ROOT / f"rebuttal_runs/E6B_full24/challenges/blind_{i:04d}_setA/agent_timing.json"
            if p.exists():
                llm_counts.append(json.load(open(p)).get("candidate_tests"))
        dec = json.load(open(REQ / "nonllm_seta/nonllm_summary.json"))
        summary["LLM_vs_nonLLM"]["candidate_counts"] = {
            "LLM_setA_R0": [c for c in llm_counts if c is not None],
            "nonLLM": [d.get("candidates_tested") for d in dec if d.get("status") == "ok"],
        }

    (REQ / "requests_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: list(v) for k, v in summary.items()}, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
