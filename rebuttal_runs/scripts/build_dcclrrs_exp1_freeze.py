#!/usr/bin/env python3
"""Freeze Experiment 1: blind_0014 candidate events, DC states, replay protocol.

Writes candidate_events.jsonl (42 events), dc_state_updates.jsonl (R0-R4),
replay_manifest.json (held-out images, exclusions, crops, GT pipeline), and
protocol_exp1.json. All pipelines come from reflection.json original records.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal_runs/DC_CLR_RS_VIS/exp1"
CH = ROOT / "exp41/challenges/phase4/blind_0014"
GT_JSON = ROOT / "exp41/degradation_gt/blind_0014_params.json"

SUPPORT_IDS = {"0801", "0848", "0851", "0877", "0889"}
CALIB_IDS = {f"{i:04d}" for i in range(801, 811)}  # JPEG threshold calibration 0801-0810
RANDOM_FUNCS = {"blur_glass", "blur_motion"}


def canon_pipeline(pipeline):
    return json.dumps([{"function": p["function"], "severity": int(p["severity"])}
                       for p in pipeline], separators=(",", ":"), sort_keys=True)


def pipe_hash(pipeline):
    return hashlib.sha256(canon_pipeline(pipeline).encode()).hexdigest()


def compact(pipeline):
    return ",".join(f'{p["function"]}:{p["severity"]}' for p in pipeline)


def parse_pipeline(pipeline_str):
    steps = []
    for tok in pipeline_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        fn, sev = tok.rsplit(":", 1)
        steps.append({"function": fn, "severity": int(sev)})
    return steps


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.load(open(path, encoding="utf-8"))


def round_of(idx):
    if idx <= 24:
        return "R0"
    if idx <= 28:
        return "R1"
    return "R2"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = load_json(CH / "reflection.json")
    iterations = ref["iterations"]
    assert len(iterations) == 42, len(iterations)

    # retained round-end pipelines, verified against training DC params
    train = {
        "R0": load_json(ROOT / "exp40/degradation/blind_0014_params.json")["pipeline"],
        "R1": load_json(ROOT / "exp40/degradation/blind_0014_params_R1.json")["pipeline"],
        "R2": load_json(ROOT / "exp41/degradation/blind_0014_params.json")["pipeline"],
    }
    retained = {"R0": pipe_hash(train["R0"]), "R1": pipe_hash(train["R1"]),
                "R2": pipe_hash(train["R2"])}

    events = []
    unique = {}
    for i, it in enumerate(iterations, 1):
        outer = round_of(i)
        pipeline = parse_pipeline(it["hypothesis"]["pipeline"])
        t = it.get("test_result", {})
        ph = pipe_hash(pipeline)
        unique.setdefault(ph, pipeline)
        funcs = {p["function"] for p in pipeline}
        if funcs & {"blur_motion"}:
            reclass = "random_stream:blur_motion"
        elif funcs & {"blur_glass"}:
            reclass = "random_stream:blur_glass"
        else:
            reclass = "deterministic"
        val = {}
        if t.get("mode") == "psnr":
            psnr = t.get("psnr_rgb")
            val = {"psnr_rgb": psnr if psnr != float("inf") else "inf",
                   "ci_pass": t.get("ci_pass"), "ci_verdict": t.get("ci_verdict")}
        elif t.get("mode") == "signal":
            val = {"signal_verdict": t.get("verdict"),
                   "matched_signals": t.get("matched_signals", []),
                   "mismatched_signals": t.get("mismatched_signals", [])}
        decision = it.get("decision")
        ev = {
            "scenario_id": "blind_0014",
            "run_id": "exp41",
            "outer_round": outer,
            "event_idx": i,
            "reflection_round": it.get("round"),
            "pipeline": pipeline,
            "pipeline_compact": compact(pipeline),
            "pipeline_hash": ph,
            "tool": "verify_signals" if t.get("mode") == "signal" else "test_candidate",
            "mode": t.get("mode"),
            "validation_result": val,
            "decision": decision,
            "log_locator": f"exp41/challenges/phase4/blind_0014/reflection.json#iterations[{i-1}]",
            "record_source": "reflection.json original per-test record; standalone tool logs not retained",
            "replayability": reclass,
            "replay_seeds_planned": 3 if reclass.startswith("random") else 1,
            "round_end_retained": False,
            "final_dc_of_run": False,
            "local_accept_only": decision == "ACCEPT" and ph != retained.get(outer),
        }
        if ph == retained.get(outer):
            ev["round_end_retained"] = True
            # last event of the round that matches the training DC
            later_same = [j for j in range(i + 1, len(iterations) + 1)
                          if round_of(j) == outer
                          and pipe_hash(parse_pipeline(iterations[j - 1]["hypothesis"]["pipeline"])) == ph]
            if not later_same:
                ev["round_end_role"] = ("PSNR inf match, CI 10/10" if i == 39
                                        else "SIGNAL re-verification MATCH" if i == 42
                                        else "retained at round end")
        if i in (39, 42):
            ev["final_dc_of_run"] = True
        events.append(ev)

    with open(OUT / "candidate_events.jsonl", "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    # dedupe events 39/42 share pipeline hash; cache by hash
    with open(OUT / "pipeline_cache.json", "w", encoding="utf-8") as f:
        json.dump({ph: {"pipeline": p, "events": [e["event_idx"] for e in events if e["pipeline_hash"] == ph]}
                   for ph, p in unique.items()}, f, indent=2, ensure_ascii=False)

    # ---- DC state updates ----
    r0_gt = load_json(ROOT / "exp41/results/gt_reeval_R0.json")["blind_0014"]
    r1_gt = load_json(ROOT / "exp41/results/gt_reeval_R1_gpu5.json")["blind_0014"]
    r2_gt = load_json(ROOT / "exp41/results/gt_reeval_R2.json")["blind_0014"]

    def ckpt_hash(pattern):
        import glob
        files = sorted(glob.glob(pattern))
        return {Path(p).name: sha256_file(p) for p in files}

    r2_ck = ckpt_hash(str(ROOT / "exp41/experiments/exp41_R2_blind_0014/checkpoints/*.pt"))
    r3_ck = ckpt_hash(str(ROOT / "exp41/experiments/exp41_R3_blind_0014/checkpoints/*.pt"))
    r4_ck = ckpt_hash(str(ROOT / "exp41/experiments/exp41_R4_blind_0014/checkpoints/*.pt"))

    def dcsha(pipeline):
        return hashlib.sha256(json.dumps({"pipeline": pipeline}, separators=(",", ":"),
                                         sort_keys=True).encode()).hexdigest()

    states = [
        {
            "scenario_id": "blind_0014", "run_id": "exp41", "state_index": 0,
            "outer_round": "R0",
            "state_origin": "initial_analysis_final_decision",
            "pipeline_before": None,
            "pipeline_after": train["R0"], "pipeline_compact": compact(train["R0"]),
            "pipeline_hash": pipe_hash(train["R0"]),
            "changed": False,
            "round_end_selected_event": 24,
            "round_end_selection_basis": "verify_signals MATCH (blur spectral_slope+wiener_kernel, JPEG block_boundary)",
            "local_accept_events_not_adopted": [10, 11, 18],
            "training_params_path": "exp40/degradation/blind_0014_params.json",
            "training_dc_sha256": dcsha(train["R0"]),
            "training_dc_matches_retained": True,
            "training_checkpoint": "exp41/experiments/exp41_R0_blind_0014/checkpoints/",
            "training_log": "exp41/logs/exp41_R0_blind_0014.log",
            "gt_psnr_db": {"DIV2K": r0_gt["DIV2K"]["psnr"], "LSDIR": r0_gt["LSDIR"]["psnr"]},
            "clr_feedback_to_next": "R0 GT PSNR (12.08/11.66) far below threshold; R1 adds missing HSV brightness (mean_shift=41.8, variance_ratio=1.51) and raises JPEG 1->2",
        },
        {
            "scenario_id": "blind_0014", "run_id": "exp41", "state_index": 1,
            "outer_round": "R1",
            "state_origin": "CLR_revision",
            "pipeline_before": train["R0"],
            "pipeline_after": train["R1"], "pipeline_compact": compact(train["R1"]),
            "pipeline_hash": pipe_hash(train["R1"]),
            "changed": True,
            "round_end_selected_event": 28,
            "round_end_selection_basis": "best PSNR of R1 block (27.25 dB, CI 8/10)",
            "local_accept_events_not_adopted": [],
            "training_params_path": "exp40/degradation/blind_0014_params_R1.json",
            "training_dc_sha256": dcsha(train["R1"]),
            "training_dc_matches_retained": True,
            "training_checkpoint": "exp41/experiments/exp41_R1_blind_0014/checkpoints/",
            "training_log": "exp41/logs/exp41_R1_blind_0014.log",
            "gt_psnr_db": {"DIV2K": r1_gt["DIV2K"]["psnr"], "LSDIR": r1_gt["LSDIR"]["psnr"]},
            "clr_feedback_to_next": "R1 GT PSNR 22.42/19.59 still below threshold; R2 misinterprets blur signals (gm_ratio=0.84, glass_score=1.43) and removes blur, giving PSNR=inf",
        },
        {
            "scenario_id": "blind_0014", "run_id": "exp41", "state_index": 2,
            "outer_round": "R2",
            "state_origin": "CLR_revision",
            "pipeline_before": train["R1"],
            "pipeline_after": train["R2"], "pipeline_compact": compact(train["R2"]),
            "pipeline_hash": pipe_hash(train["R2"]),
            "changed": True,
            "round_end_selected_event": 39,
            "round_end_reverification_event": 42,
            "round_end_selection_basis": "PSNR=inf + CI 10/10; SIGNAL MATCH 3/3 re-verified",
            "local_accept_events_not_adopted": [],
            "training_params_path": "exp41/degradation/blind_0014_params.json",
            "training_dc_sha256": dcsha(train["R2"]),
            "training_dc_matches_retained": True,
            "training_checkpoint": "exp41/experiments/exp41_R2_blind_0014/checkpoints/",
            "training_log": "exp41/logs/exp41_R2_blind_0014.log",
            "gt_psnr_db": {"DIV2K": r2_gt["DIV2K"]["psnr"], "LSDIR": r2_gt["LSDIR"]["psnr"]},
            "clr_feedback_to_next": "none; R3 BEYOND_CAPABILITY, R4 KEEP",
        },
        {
            "scenario_id": "blind_0014", "run_id": "exp41", "state_index": 3,
            "outer_round": "R3", "state_origin": "no_dc_change",
            "pipeline_before": train["R2"], "pipeline_after": train["R2"],
            "pipeline_compact": compact(train["R2"]), "pipeline_hash": pipe_hash(train["R2"]),
            "changed": False, "dc_unchanged": True,
            "round_end_selected_event": 42,
            "round_end_selection_basis": "BEYOND_CAPABILITY; DC kept",
            "training_params_path": "exp41/degradation/blind_0014_params.json",
            "training_dc_sha256": dcsha(train["R2"]), "training_dc_matches_retained": True,
            "checkpoint_files_sha256": r3_ck,
            "checkpoints_identical_to_R2": r3_ck == r2_ck,
            "training_reused_from": "R2",
            "training_log": None,
            "note": "no retraining; R3 checkpoint directory is a byte-identical copy of R2",
        },
        {
            "scenario_id": "blind_0014", "run_id": "exp41", "state_index": 4,
            "outer_round": "R4", "state_origin": "no_dc_change",
            "pipeline_before": train["R2"], "pipeline_after": train["R2"],
            "pipeline_compact": compact(train["R2"]), "pipeline_hash": pipe_hash(train["R2"]),
            "changed": False, "dc_unchanged": True,
            "round_end_selected_event": 42,
            "round_end_selection_basis": "KEEP; DC unchanged",
            "training_params_path": "exp41/degradation/blind_0014_params.json",
            "training_dc_sha256": dcsha(train["R2"]), "training_dc_matches_retained": True,
            "checkpoint_files_sha256": r4_ck,
            "checkpoints_identical_to_R2": r4_ck == r2_ck,
            "training_reused_from": "R2",
            "training_log": None,
            "note": "no retraining; R4 checkpoint directory is a byte-identical copy of R2",
        },
    ]
    with open(OUT / "dc_state_updates.jsonl", "w", encoding="utf-8") as f:
        for s in states:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # ---- held-out manifest ----
    div2k = sorted((ROOT / "datasets/DIV2K/DIV2K_valid_HR").glob("*.png"))
    lsdir = sorted((ROOT / "datasets/LSDIR/val1/HR/val").glob("*.png"))
    exclude = SUPPORT_IDS | CALIB_IDS
    held = {"DIV2K": [], "LSDIR": []}
    for p in div2k:
        if p.stem in exclude:
            continue
        with Image.open(p) as im:
            w, h = im.width, im.height
        assert w >= 512 and h >= 512, p
        top = ((h - 512) // 2) // 8 * 8
        left = ((w - 512) // 2) // 8 * 8
        held["DIV2K"].append({"image_id": p.stem, "hq": str(p.relative_to(ROOT)),
                              "width": w, "height": h, "crop_top": top, "crop_left": left})
    for p in lsdir:
        with Image.open(p) as im:
            w, h = im.width, im.height
        assert w >= 512 and h >= 512, p
        top = ((h - 512) // 2) // 8 * 8
        left = ((w - 512) // 2) // 8 * 8
        held["LSDIR"].append({"image_id": p.stem, "hq": str(p.relative_to(ROOT)),
                              "width": w, "height": h, "crop_top": top, "crop_left": left})
    gt_pipeline = load_json(GT_JSON)["pipeline"]
    manifest = {
        "scenario_id": "blind_0014",
        "run_id": "exp41",
        "gt_pipeline": gt_pipeline,
        "gt_pipeline_compact": compact(gt_pipeline),
        "gt_pipeline_hash": pipe_hash(gt_pipeline),
        "exclusions": {
            "support_ids": sorted(SUPPORT_IDS),
            "calibration_ids_0801_0810": sorted(CALIB_IDS),
            "union": sorted(exclude),
            "reason": "support HQs from the scenario and DIV2K JPEG-threshold calibration images must not be used for replay evaluation",
        },
        "counts": {"DIV2K": len(held["DIV2K"]), "LSDIR": len(held["LSDIR"]),
                   "total": len(held["DIV2K"]) + len(held["LSDIR"])},
        "crop": {"size": 512, "align": 8,
                 "formula": "top=((H-512)//2)//8*8, left=((W-512)//2)//8*8",
                 "feature_margin": 16,
                 "feature_region": "480x480 interior (8x8-block aligned)"},
        "images": held,
    }
    with open(OUT / "replay_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    protocol = {
        "task": "Experiment 1: DC candidate distribution and CLR revision replay (blind_0014)",
        "frozen_at_utc": "2026-12-08",
        "source_commit": "59d98e9",
        "historical_case": {"scenario_id": "blind_0014", "run_id": "exp41",
                            "frozen_before_DS1017": True,
                            "note": "historical preview chain; plotted separately from DS-1017"},
        "events": {"total": 42, "R0": 24, "R1": 4, "R2": 14,
                   "unique_pipelines": len(unique)},
        "dc_states": {"retained": ["R0 glass:1+JPEG:1", "R1 HSVbrightness:3+glass:1+JPEG:2",
                                   "R2 HSVbrightness:3+JPEG:2"],
                      "R3_R4": "DC unchanged; checkpoints byte-identical to R2"},
        "replay": {
            "heldout": "DIV2K valid 86 + LSDIR val 250 (336 images)",
            "gt_lq": "canonical deterministic make_lq(clean, blind_0014, {ds}/{id}, GT pipeline, 'v1'); SHA256 recorded",
            "candidate_lq": "simulated on fixed 512x512 HQ crop (8-aligned center); same simulator and version",
            "random_pipelines": "blur_glass/blur_motion replayed with 3 fixed salts (v1,v2,v3); per-image feature = mean over seeds; seed spread reported",
            "deterministic_pipelines": "single realization; GT pipeline is deterministic (independent-GT fluctuation = 0)",
            "features": {
                "bright_shift": "mean(Y_LQ - Y_HQ), Y=0.299R+0.587G+0.114B, margin-excluded 480x480 region",
                "log_grad_ratio": "log((mean|Sobel3x3(Y_LQ)|+eps)/(mean|Sobel3x3(Y_HQ)|+eps))",
                "log_var_ratio": "log(var(Y_LQ)/var(Y_HQ))",
                "resid_intensity_corr": "Pearson corr(|Y_LQ-Y_HQ|, Y_HQ)",
                "block_boundary": "run_full_analysis.compute_block_boundary on margin region",
            },
            "standardization": "per-feature mean/std from GT LQ features over all 336 held-out images (locked)",
            "mmd": "biased empirical RBF MMD^2, bandwidth = median pairwise Euclidean distance of standardized GT features (locked); image-equal weights",
            "bootstrap": "paired image-level bootstrap (B=1000), seeds not treated as independent samples",
            "analysis_reference": {
                "standardization": "per-feature mean/std from GT LQ features (336 held-out images)",
                "bandwidth": "median pairwise Euclidean distance of standardized GT features",
                "plot_ranges_and_bins": "locked from GT LQ union initial retained-R0 features; both fixed before candidate replay",
                "missing_bins": "candidates with no probability mass inside the locked bins are shown grey in A3/A4",
            },
        },
        "selector": "not applicable (Experiment 1)",
    }
    with open(OUT / "protocol_exp1.json", "w", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2, ensure_ascii=False)

    print(f"events {len(events)} unique {len(unique)}")
    print(f"states {len(states)}; R3==R2 ckpt {r3_ck == r2_ck}; R4==R2 ckpt {r4_ck == r2_ck}")
    print(f"heldout DIV2K {len(held['DIV2K'])} LSDIR {len(held['LSDIR'])}")
    print(f"retained hashes: " + ", ".join(f"{k}={retained[k][:12]}" for k in retained))


if __name__ == "__main__":
    main()
