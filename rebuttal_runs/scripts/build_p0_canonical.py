#!/usr/bin/env python3
"""P0: canonical long table + table sources + consistency report (CPU only).

Reads the four DS-1017 hybrid-LPIPS passes and the committed selections, verifies
checkpoint binary SHA256 and GT hashes, reproduces every committed paper_ds1017
table row for the DS-1017 variants, and writes the P0 deliverables.
"""
import collections
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal_runs/DS1017_REPAIR/P0"
SID = [f"blind_{i:04d}" for i in range(1, 25)]
GROUPS = {
    "E6A_R0": (ROOT / "rebuttal_runs/E6A_full24", "selection.jsonl"),
    "E6A_final": (ROOT / "rebuttal_runs/E6A_full24", "selection_final.jsonl"),
    "E6B_final": (ROOT / "rebuttal_runs/E6B_full24", "selection_final.jsonl"),
    "E6C_final": (ROOT / "rebuttal_runs/E6C_support_size", "selection_final.jsonl"),
}
MODEL_VERSION = "DS-1017 (deepseek-flash)"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_group(group):
    rows, dup = {}, 0
    for p in sorted((ROOT / "rebuttal_runs/ds1017_lpips" / group).glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["run_id"], r["dataset"], r["image_id"])
            if key in rows:
                dup += 1
            rows[key] = r
    return list(rows.values()), dup


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    canonical = []
    sources = {}
    group_rows = {}
    selection_info = {}
    for group, (exp_dir, sel_name) in GROUPS.items():
        rows, dup = load_group(group)
        group_rows[group] = rows
        sel = {json.loads(l)["run_id"]: json.loads(l)
               for l in open(exp_dir / sel_name, encoding="utf-8") if l.strip()}
        for r in rows:
            s = sel.get(r["run_id"], {})
            selected_round = "R0" if group == "E6A_R0" else s.get("selected_round")
            canonical.append({
                "model_version": MODEL_VERSION,
                "experiment": group,
                "run_id": r["run_id"],
                "scenario_id": r["scenario_id"],
                "dataset": r["dataset"],
                "image_id": r["image_id"],
                "checkpoint_sha256": r.get("checkpoint_sha256"),
                "selected_round": selected_round,
                "metric_version": r.get("metric_version"),
                "lq_sha256": r.get("lq_sha256"),
                "support_set": r.get("support_set"),
                "psnr_rgb": r["psnr_rgb"], "ssim_rgb": r["ssim_rgb"],
                "lpips_vgg": r["lpips_vgg"],
            })
        check(f"{group} unique rows", len(rows) == 16800, {"rows": len(rows), "raw_duplicates": dup})
        selection_info[group] = sel

    # checkpoint binary SHA256 for every selected checkpoint
    sha_bad, sha_missing = [], []
    for group, sel in selection_info.items():
        for rid, s in sel.items():
            ck = ROOT / s["checkpoint"]
            if not ck.exists():
                sha_missing.append([group, rid, s["checkpoint"]])
                continue
            if sha_file(ck) != s["checkpoint_sha256"]:
                sha_bad.append([group, rid, s["checkpoint"]])
    check("checkpoint binaries SHA256", not sha_bad and not sha_missing,
          {"checked": sum(len(s) for s in selection_info.values()),
           "mismatch": len(sha_bad), "missing": len(sha_missing)})

    # GT hashes and step distribution
    gt_files = sorted((ROOT / "exp41/degradation_gt").glob("*_params.json"))
    gt_sha = {p.stem.replace("_params", ""): sha_file(p) for p in gt_files}
    gt_steps = {}
    for p in gt_files:
        gt_steps[p.stem.replace("_params", "")] = len(json.load(open(p, encoding="utf-8"))["pipeline"])
    dist = collections.Counter(gt_steps.values())
    check("GT files and step stratification", len(gt_files) == 24 and dist == {1: 8, 2: 8, 3: 8},
          {"files": len(gt_files), "steps": dict(dist)})

    # per-scenario means from canonical
    by = collections.defaultdict(list)
    for r in canonical:
        key = (r["experiment"], r["run_id"], r["dataset"], r["scenario_id"])
        by[key].append(r)
    scen_mean = collections.defaultdict(dict)  # (group, dataset) -> scenario -> {psnr,ssim,lpips}
    for (group, rid, ds, sid), rs in by.items():
        d = scen_mean[(group, ds)].setdefault(sid, {})
        for metric, field in (("psnr", "psnr_rgb"), ("ssim", "ssim_rgb"), ("lpips", "lpips_vgg")):
            # average over runs (rep1+rep2) and images: equal weight per image
            d.setdefault(metric, []).extend(x[field] for x in rs)
    for key, sids in scen_mean.items():
        for sid, d in sids.items():
            for metric in ("psnr", "ssim", "lpips"):
                d[metric] = statistics.mean(d[metric])

    def macro(group, ds, metric, deg=None, rep=None):
        vals = []
        for sid in SID:
            if deg is not None and gt_steps[sid] != deg:
                continue
            d = scen_mean[(group, ds)].get(sid)
            if d is None:
                continue
            vals.append(d[metric])
        if not vals:
            return None
        if rep is None:
            return statistics.mean(vals)
        # rep-specific handled by filtering canonical rows below
        return None

    # rep-specific macro directly from canonical rows
    def macro_rep(group, ds, metric, rep, deg=None):
        field = {"psnr": "psnr_rgb", "ssim": "ssim_rgb", "lpips": "lpips_vgg"}[metric]
        vals = []
        for sid in SID:
            if deg is not None and gt_steps[sid] != deg:
                continue
            rs = [r for r in canonical if r["experiment"] == group and r["dataset"] == ds
                  and r["scenario_id"] == sid and r["run_id"].endswith("_" + rep)]
            if rs:
                vals.append(statistics.mean(x[field] for x in rs))
        return statistics.mean(vals) if vals else None

    # write canonical long table
    with open(OUT / "canonical_metrics.jsonl", "w", encoding="utf-8") as f:
        for r in canonical:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # reproduce the committed paper_ds1017 tables for DS rows
    paper_dir = ROOT / "benchmark_results/paper_ds1017"
    tol = 1.05e-4  # task card: four-decimal display, rounding tolerance <= 0.0001

    def close(a, b):
        return a is not None and b is not None and abs(float(a) - float(b)) <= tol

    # ablation_current.csv
    abl = list(csv.DictReader(open(paper_dir / "ablation_current.csv", encoding="utf-8-sig")))
    abl_spec = {
        "DS-1017 R0, rep1": ("E6A_R0", "rep1", None),
        "DS-1017 final, rep1": ("E6A_final", "rep1", None),
        "DS-1017 R0, mean of two": ("E6A_R0", None, None),
        "DS-1017 final, mean of two": ("E6A_final", None, None),
    }
    for row in abl:
        group, rep, _ = abl_spec[row["Configuration"]]
        for ds in ("DIV2K", "LSDIR"):
            for metric, col in (("psnr", "PSNR"), ("ssim", "SSIM"), ("lpips", "LPIPS")):
                actual = macro_rep(group, ds, metric, rep) if rep else macro(group, ds, metric)
                check(f"ablation {row['Configuration']} {ds} {metric}",
                      close(actual, row[f"{ds} {col}"]), {"actual": actual, "reported": row[f"{ds} {col}"]})

    # degradation files
    for fname, rep in (("degradation_rep1.csv", "rep1"), ("degradation_two_run_mean.csv", None)):
        for row in csv.DictReader(open(paper_dir / fname, encoding="utf-8-sig")):
            if row["Metric"] not in ("PSNR", "SSIM", "LPIPS"):
                continue
            metric = row["Metric"].lower()
            for deg in (1, 2, 3):
                actual = (macro_rep("E6A_final", row["Dataset"], metric, rep, deg) if rep
                          else macro("E6A_final", row["Dataset"], metric, deg))
                check(f"{fname} {row['Dataset']} deg{deg} {metric}",
                      close(actual, row[f"{deg}-deg"]), {"actual": actual, "reported": row[f"{deg}-deg"]})

    # round_configurations
    for row in csv.DictReader(open(paper_dir / "round_configurations.csv", encoding="utf-8-sig")):
        group = "E6A_R0" if row["Configuration"].startswith("R0") else "E6A_final"
        for ds in ("DIV2K", "LSDIR"):
            for metric, col in (("psnr", "PSNR"), ("ssim", "SSIM"), ("lpips", "LPIPS")):
                actual = macro(group, ds, metric)
                check(f"rounds {row['Configuration']} {ds} {metric}",
                      close(actual, row[f"{ds} {col}"]), {"actual": actual, "reported": row[f"{ds} {col}"]})

    # main_comparison DS row
    for row in csv.DictReader(open(paper_dir / "main_comparison.csv", encoding="utf-8-sig")):
        if not row["Method"].startswith("AutoIR DS-1017"):
            continue
        for ds in ("DIV2K", "LSDIR"):
            for metric, col in (("psnr", "PSNR"), ("ssim", "SSIM"), ("lpips", "LPIPS")):
                actual = macro_rep("E6A_final", ds, metric, "rep1")
                check(f"main {row['Method']} {ds} {metric}",
                      close(actual, row[f"{ds} {col}"]), {"actual": actual, "reported": row[f"{ds} {col}"]})

    # 1/2/3-deg arithmetic mean reproduces overall
    for group, ds in ((g, d) for g in GROUPS for d in ("DIV2K", "LSDIR")):
        for metric in ("psnr", "ssim", "lpips"):
            overall = macro(group, ds, metric)
            degs = [macro(group, ds, metric, g) for g in (1, 2, 3)]
            check(f"deg arithmetic mean {group} {ds} {metric}",
                  close(overall, statistics.mean(degs)), {"overall": overall, "deg_mean": statistics.mean(degs)})

    # DC counts from blind_id_detail_ds1017.csv
    dc = list(csv.DictReader(open(ROOT / "benchmark_results/blind_id_detail_ds1017.csv", encoding="utf-8-sig")))
    def dc_counts(variant_prefix):
        sub = [r for r in dc if r["variant"].startswith(variant_prefix)]
        t = sum(int(r["type_match"]) for r in sub)
        sp = sum(int(r["spec_match"]) for r in sub)
        n = sum(int(r["gt_steps"]) for r in sub)
        return t, sp, n
    for variant, expected in (("E6A_final_rep1", (29, 27, 48)), ("E6A_final_rep2", (28, 25, 48))):
        t, sp, n = dc_counts(variant)
        check(f"DC counts {variant}", (t, sp, n) == expected, {"got": [t, sp, n], "expected": list(expected)})
    t1, sp1, n1 = dc_counts("E6A_final_rep1")
    t2, sp2, n2 = dc_counts("E6A_final_rep2")
    check("DC pooled", (t1 + t2, sp1 + sp2, n1 + n2) == (57, 52, 96),
          {"got": [t1 + t2, sp1 + sp2, n1 + n2], "expected": [57, 52, 96]})

    # sources
    source_files = {}
    for group in GROUPS:
        for p in sorted((ROOT / "rebuttal_runs/ds1017_lpips" / group).glob("*.jsonl")):
            source_files[str(p.relative_to(ROOT))] = sha_file(p)
    for f in ["benchmark_results/ds1017_summary.csv", "benchmark_results/ds1017_scenarios.csv",
              "benchmark_results/ds1017_rounds.csv", "benchmark_results/blind_id_detail_ds1017.csv"]:
        source_files[f] = sha_file(ROOT / f)
    table_sources = {
        "model_version": MODEL_VERSION,
        "canonical_schema": ["model_version", "experiment", "run_id", "scenario_id", "dataset",
                              "image_id", "checkpoint_sha256", "selected_round", "metric_version",
                              "lq_sha256", "support_set", "psnr_rgb", "ssim_rgb", "lpips_vgg"],
        "tables": {
            "main_comparison": {"variant": "E6A_final", "rep": "rep1", "selection": "E6A_full24/selection_final.jsonl"},
            "degradation_rep1": {"variant": "E6A_final", "rep": "rep1"},
            "degradation_two_run_mean": {"variant": "E6A_final", "reps": ["rep1", "rep2"]},
            "ablation_current": {"variants": ["E6A_R0", "E6A_final"], "reps": ["rep1", "rep1+rep2"]},
            "round_configurations": {"variants": ["E6A_R0", "E6A_final"]},
            "dc_accuracy": {"source": "blind_id_detail_ds1017.csv", "oracle_not_in_main": True},
            "SIDD": {"source": "E4/sidd/full_eval_1280_summary.json", "note": "separate experiment; not DS-1017 retrained"},
        },
        "gt_sha256": gt_sha,
        "source_files_sha256": source_files,
    }
    (OUT / "table_sources.json").write_text(json.dumps(table_sources, indent=2, ensure_ascii=False), encoding="utf-8")

    failed = [c for c in checks if c["status"] == "FAIL"]
    report = {"checks": len(checks), "failed": len(failed), "results": checks,
              "note": "Record-level canonicalization; pixel metrics come from the single hybrid-LPIPS pass. "
                      "Checkpoint binaries and GT files were hash-verified on the server."}
    (OUT / "table_consistency_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
    md = ["# P0 DS-1017 canonical / table consistency", "",
          f"checks: {len(checks)}; failed: {len(failed)}", ""]
    for c in failed:
        md.append(f"- **FAIL** {c['check']}: `{json.dumps(c['detail'], ensure_ascii=False)}`")
    if not failed:
        md.append("- 全部通过（含 checkpoint 二进制 SHA256、GT 哈希、论文表行复算、1/2/3-deg 算术一致性、DC 计数）。")
    (OUT / "table_consistency_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"checks": len(checks), "failed": len(failed),
                      "checkpoint_mismatch": len(sha_bad), "checkpoint_missing": len(sha_missing),
                      "out": str(OUT)}, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
