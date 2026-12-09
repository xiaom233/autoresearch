#!/usr/bin/env python3
"""Exp2 RS selector replay: real support diagnosis + diagnosis-input intervention.

Real replay: run the project signal analyzer on each controlled task's five
support pairs, aggregate with the frozen rule controller's `aggregate`, and
feed the resulting DC pipeline into the frozen `rs_for` selector.
Intervention: replace the diagnosis package with self-consistent contrast+JPEG,
motion+JPEG and JPEG-only bundles and record the selector output.

Evidence level is a codified rule implementation, not an LLM-agent replay
(disclosed in protocol.json); no GT pipeline is used by the selector.
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP2 = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/exp2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rebuttal_runs/scripts"))

import rule_controller as rc  # noqa: E402

TASKS = ["T1_contrast_jpeg", "T2_motion_jpeg", "T3_jpeg_only"]


def analyze_pair(args):
    task, i = args
    target = EXP2 / "support" / task / f"degraded_{i}.png"
    clean = EXP2 / "support" / task / f"clean_{i}.png"
    cache = EXP2 / "selector" / f"{task}_p{i}.json"
    if cache.exists():
        return task, i, json.loads(cache.read_text())
    try:
        r = subprocess.run([rc.PY, str(rc.RFA), "--target", str(target), "--clean", str(clean)],
                           capture_output=True, text=True, timeout=1800, env=rc._cpu_env())
    except Exception as e:
        return task, i, {"analysis_error": f"{type(e).__name__}: {e}"}
    if r.returncode != 0:
        return task, i, {"analysis_error": (r.stderr or r.stdout)[-800:]}
    d = rc.parse_rfa(r.stdout)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return task, i, d


def signals_summary(a):
    out = {"compression_block_boundary":
           a.get("step1_compression", {}).get("signals", {}).get("block_boundary"),
           "blur_fft_anisotropy":
           a.get("step3_blur", {}).get("signals", {}).get("FFT_anisotropy"),
           "global_variance_ratio":
           a.get("step4_global", {}).get("signals", {}).get("variance_ratio")}
    return out


def bundle_analysis(vr, aniso, bb=1.6):
    return {"step1_compression": {"signals": {"block_boundary": bb}},
            "step3_blur": {"signals": {"FFT_anisotropy": aniso}},
            "step4_global": {"signals": {"variance_ratio": vr}}}


def main():
    (EXP2 / "selector").mkdir(parents=True, exist_ok=True)
    jobs = [(t, i) for t in TASKS for i in range(5)]
    analyses = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(analyze_pair, j): j for j in jobs}
        for fut in as_completed(futs):
            t, i, d = fut.result()
            analyses.setdefault(t, {})[i] = d
            print(f"[rfa] {t} pair{i} ok", flush=True)

    out = {"implementation": "frozen rule_controller.rs_for (codified rule selector)",
           "evidence_level": "rule implementation, not LLM-agent replay (disclosed)",
           "gt_used_by_selector": False,
           "tasks": {}, "intervention": {}}
    out["analysis_errors"] = {}
    for t in TASKS:
        valid = [analyses[t][i] for i in range(5) if "analysis_error" not in analyses[t][i]]
        errors = {str(i): analyses[t][i]["analysis_error"]
                  for i in range(5) if "analysis_error" in analyses[t][i]}
        if errors:
            out["analysis_errors"][t] = errors
        if len(valid) < 3:
            out["tasks"][t] = {"status": "INSUFFICIENT_ANALYSIS", "n_valid": len(valid)}
            print(f"[real] {t}: insufficient analysis ({len(valid)}/5)", flush=True)
            continue
        steps = [rc.dc_from_one(d) for d in valid]
        pipeline, agg = rc.aggregate(steps)
        rule, arch = rc.rs_for(pipeline, agg, valid)
        out["tasks"][t] = {
            "n_valid_pairs": len(valid),
            "diagnosed_pipeline": [{"function": f, "severity": int(s), "category": c}
                                   for f, s, c in pipeline],
            "diagnosed_compact": ",".join(f"{f}:{s}" for f, s, _ in pipeline),
            "aggregated": agg,
            "rs_rule": rule, "arch": arch,
            "per_pair_signals": {str(i): signals_summary(valid[j])
                                 for j, i in enumerate(
                                     [i for i in range(5) if "analysis_error" not in analyses[t][i]])},
        }
        print(f"[real] {t}: {out['tasks'][t]['diagnosed_compact']} -> {rule}", flush=True)

    bundles = {
        "contrast_jpeg": ([("contrast_strengthen_stretch", 4, "contrast"),
                           ("compression_jpeg", 2, "compression")],
                          bundle_analysis(vr=1.35, aniso=1.0)),
        "motion_jpeg": ([("blur_motion", 3, "blur"), ("compression_jpeg", 2, "compression")],
                        bundle_analysis(vr=1.0, aniso=2.6)),
        "jpeg_only": ([("compression_jpeg", 2, "compression")],
                      bundle_analysis(vr=1.0, aniso=1.0)),
        "contrast_jpeg_vr_in_range": ([("contrast_strengthen_stretch", 4, "contrast"),
                                       ("compression_jpeg", 2, "compression")],
                                      bundle_analysis(vr=1.0, aniso=1.0)),
        "motion_jpeg_low_anisotropy": ([("blur_motion", 3, "blur"),
                                        ("compression_jpeg", 2, "compression")],
                                       bundle_analysis(vr=1.0, aniso=1.0)),
    }
    for name, (pipeline, ana) in bundles.items():
        rule, arch = rc.rs_for(pipeline, {}, [ana])
        out["intervention"][name] = {
            "pipeline": [{"function": f, "severity": s, "category": c}
                         for f, s, c in pipeline],
            "analysis": ana, "rs_rule": rule, "arch": arch,
        }
        print(f"[intervention] {name}: {rule}", flush=True)

    (EXP2 / "selector_replay.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", (EXP2 / "selector_replay.json").relative_to(ROOT))


if __name__ == "__main__":
    main()
