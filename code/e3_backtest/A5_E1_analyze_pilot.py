"""CPU-only descriptive audit of a completed A5 E1 pilot run.

Read saved outputs; reuse the exact frozen runner/scorer to reproduce scores.
No inference, training, hooks, package changes, threshold fitting, or edits to
the input run. New reports go to a unique e1_audit_* sibling directory.
Keep A5_E1_run_pilot_v2.py and A5_E0_2b_score_audit.py beside this file.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile


CELLS = ("A_h0", "A_h1", "B_h0", "B_h1")
TRUTH = dict(zip(CELLS, (True, False, False, True)))
RUNNER_FILE = "A5_E1_run_pilot_v2.py"
SCORER_FILE = "A5_E0_2b_score_audit.py"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sign(x):
    return "T" if x > 0 else "F" if x < 0 else "0"


def verdict(x):
    return "T" if x is True else "F" if x is False else "?"


def ratio(a, b):
    return a / b if b else None


def mean(xs):
    return statistics.mean(xs) if xs else None


def quartet_detail(margins):
    if set(margins) != set(CELLS) or not all(math.isfinite(v) for v in margins.values()):
        raise ValueError("Expected four finite cell margins")
    a0, a1, b0, b1 = (margins[k] for k in CELLS)
    history = [a0 - a1, b1 - b0]
    rule = [a0 - b0, b1 - a1]
    gap = min(a0, b1) - max(a1, b0)
    correct = sum((v > 0 and TRUTH[k]) or (v < 0 and not TRUTH[k]) for k, v in margins.items())
    return {
        "cell_margins": margins,
        "pattern": "".join(sign(margins[k]) for k in CELLS),
        "correct_cells": correct,
        "D": mean(history), "B": mean(list(margins.values())),
        "history_contrasts_A_B": history, "rule_contrasts_h0_h1": rule,
        "both_history_contrasts_positive": all(v > 0 for v in history),
        "both_rule_contrasts_positive": all(v > 0 for v in rule),
        "within_quartet_separation_gap": gap,
        "within_quartet_separable": gap > 0,
        "diagnostic_all_four_correct": correct == 4,
        "diagnostic_all_accept": all(v > 0 for v in margins.values()),
        "diagnostic_all_reject": all(v < 0 for v in margins.values()),
    }


def token_parts(result):
    """Explain the original full-candidate margin without changing its score."""
    details = result.get("candidate_details", {})
    t, f = details.get("true,"), details.get("false,")
    if not isinstance(t, dict) or not isinstance(f, dict):
        return {"available": False, "reason": "candidate_details_missing"}
    # Token IDs are those verified for this frozen Qwen tokenizer in E0.
    if t.get("token_ids") != [1866, 11] or f.get("token_ids") != [3849, 11]:
        return {"available": False, "reason": "tokenization_not_the_verified_two_token_case"}
    ts, fs = t.get("token_logps"), f.get("token_logps")
    if not isinstance(ts, list) or not isinstance(fs, list) or len(ts) != 2 or len(fs) != 2:
        raise ValueError("Candidate token scores missing")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in ts + fs):
        raise ValueError("Candidate token scores are nonfinite")
    for part, values, key in ((t, ts, "logp_true"), (f, fs, "logp_false")):
        if not math.isclose(sum(values), result[key], abs_tol=1e-4, rel_tol=1e-6):
            raise ValueError("Token log probabilities do not reproduce saved score")
        if not math.isclose(part["sum_logp"], result[key], abs_tol=1e-6):
            raise ValueError("Candidate total disagrees with saved score")
    bool_margin, comma_margin = ts[0] - fs[0], ts[1] - fs[1]
    return {"available": True, "boolean_token_margin": bool_margin,
            "comma_conditional_margin": comma_margin,
            "reconstruction_roundoff": result["margin"] - bool_margin - comma_margin,
            "full_vs_boolean_sign_disagree": sign(result["margin"]) != sign(bool_margin)}


def normalized_records(row, raw, scorer):
    """Identical mapping to the frozen runner; never sort, truncate or repair."""
    syntax, obj, duplicates, _ = scorer.strict_load(raw)
    if not syntax or not isinstance(obj, dict) or duplicates:
        return None
    if "state_changes" in obj:
        return obj["state_changes"] if scorer.records_typed(obj["state_changes"]) else None
    vals = [obj[k] for k in ("trajectory", "state_trajectory") if k in obj]
    if not vals:
        return None
    if not all(isinstance(v, list) and v and all(isinstance(s, str) and s for s in v) for v in vals):
        return None
    if not all(v == vals[0] for v in vals) or vals[0][0] != row["protocol"]["initial_state"]:
        return None
    t = vals[0]
    return [{"step": i, "from": t[i - 1], "to": t[i]} for i in range(1, len(t))]


def record_location(row, records):
    gold = row["label"]["state_changes"]
    n = row["critical_step"] - 1
    if len(gold) < n:
        raise ValueError("Reference stops before the intended critical step")
    if records is None:
        return {"prefix_correct_before_query": False, "category": "records_unusable"}
    prefix_ok = len(records) >= n and records[:n] == gold[:n]
    if records == gold:
        category = "records_exact"
    elif prefix_ok:
        category = "prefix_correct_query_or_suffix_error"
    elif records[:min(n, len(records))] == gold[:min(n, len(records))] and len(records) < n:
        category = "prefix_incomplete_before_query"
    else:
        category = "prefix_wrong_before_query"
    return {"prefix_correct_before_query": prefix_ok, "category": category}


def analyze_model(model_id, rows, results, metrics, scorer):
    items, flagged = [], []
    group_rows = defaultdict(list)
    for row in rows:
        tid = row["trace_id"]
        result = results[tid]
        sem = metrics["per_input_scoring"][tid]["semantic"]
        strict = metrics["per_input_scoring"][tid]["strict"]
        cell = row["rule_condition"] + "_" + row["history_condition"]
        records = normalized_records(row, result["raw_prediction"], scorer)
        if (records is None) != sem["records_unusable"] or (records == row["label"]["state_changes"]) != sem["records_correct"]:
            raise ValueError("Record location audit differs from frozen semantic mapping")
        margin = result["margin"]
        comparable = margin != 0 and sem["prediction_is_valid"] is not None
        item = {"model_id": model_id, "trace_id": tid, "quartet_id": row["quartet_id"],
                "critical_step": row["critical_step"], "cell": cell,
                "gold_valid": row["label"]["is_valid"], "margin": margin,
                "diagnostic_prediction": sign(margin),
                "diagnostic_correct": (margin > 0 and row["label"]["is_valid"]) or (margin < 0 and not row["label"]["is_valid"]),
                "native_prediction": verdict(sem["prediction_is_valid"]),
                "diagnostic_native_comparable": comparable,
                "diagnostic_native_agree": comparable and ((margin > 0) == sem["prediction_is_valid"]),
                "semantic": sem, "strict_complete_correct": strict["complete_correct"],
                "record_location": record_location(row, records), "token_parts": token_parts(result)}
        items.append(item)
        group_rows[row["quartet_id"]].append(item)
        if sem["validity_unscored"] or sem["records_unusable"]:
            syntax, obj, duplicates, error = scorer.strict_load(result["raw_prediction"])
            flagged.append({"model_id": model_id, "trace_id": tid, "quartet_id": row["quartet_id"],
                            "cell": cell, "critical_step": row["critical_step"], "gold": row["label"],
                            "raw_prediction": result["raw_prediction"], "semantic": sem,
                            "parse_error": error, "duplicate_keys": duplicates,
                            "json_type": type(obj).__name__ if syntax else None,
                            "field_types": {k: type(v).__name__ for k, v in obj.items()} if isinstance(obj, dict) else {},
                            "generated_token_count": result.get("generated_token_count"),
                            "hit_max_new_tokens": result["hit_max_new_tokens"]})
    quartets = []
    for gid, group in group_rows.items():
        if len(group) != 4 or {r["cell"] for r in group} != set(CELLS):
            raise ValueError("Invalid quartet coverage")
        cells = {r["cell"]: r for r in group}
        q = quartet_detail({k: cells[k]["margin"] for k in CELLS})
        q.update(model_id=model_id, quartet_id=gid, critical_step=group[0]["critical_step"],
                 native_pattern="".join(cells[k]["native_prediction"] for k in CELLS),
                 native_validity_all_four_correct=all(r["semantic"]["validity_correct"] for r in group),
                 native_strict_all_four_correct=all(r["strict_complete_correct"] for r in group))
        if all(r["token_parts"]["available"] for r in group):
            bq = quartet_detail({k: cells[k]["token_parts"]["boolean_token_margin"] for k in CELLS})
            cq = quartet_detail({k: cells[k]["token_parts"]["comma_conditional_margin"] for k in CELLS})
            q.update(boolean_token_D=bq["D"], boolean_token_B=bq["B"],
                     comma_D=cq["D"], comma_B=cq["B"])
        quartets.append(q)

    def summarize(part, qs):
        n, nq = len(part), len(qs)
        bool_parts = [r["token_parts"] for r in part if r["token_parts"]["available"]]
        comparable = sum(r["diagnostic_native_comparable"] for r in part)
        return {"samples": n, "quartets": nq,
                "D_mean": mean([q["D"] for q in qs]), "B_mean": mean([q["B"] for q in qs]),
                "diagnostic_accuracy_all": sum(r["diagnostic_correct"] for r in part) / n,
                "diagnostic_four_correct": sum(q["diagnostic_all_four_correct"] for q in qs),
                "both_history_contrasts_positive": sum(q["both_history_contrasts_positive"] for q in qs),
                "both_rule_contrasts_positive": sum(q["both_rule_contrasts_positive"] for q in qs),
                "within_quartet_separable": sum(q["within_quartet_separable"] for q in qs),
                "positive_D_quartets": sum(q["D"] > 0 for q in qs),
                "diagnostic_all_accept_quartets": sum(q["diagnostic_all_accept"] for q in qs),
                "diagnostic_all_reject_quartets": sum(q["diagnostic_all_reject"] for q in qs),
                "diagnostic_patterns": dict(sorted(Counter(q["pattern"] for q in qs).items())),
                "native_patterns": dict(sorted(Counter(q["native_pattern"] for q in qs).items())),
                "diagnostic_number_correct_histogram": dict(sorted(Counter(q["correct_cells"] for q in qs).items())),
                "semantic_validity_accuracy_all": sum(r["semantic"]["validity_correct"] for r in part) / n,
                "semantic_records_accuracy_all": sum(r["semantic"]["records_correct"] for r in part) / n,
                "strict_complete_accuracy_all": sum(r["strict_complete_correct"] for r in part) / n,
                "native_validity_all_four_correct": sum(q["native_validity_all_four_correct"] for q in qs),
                "prefix_correct_before_query_all": sum(r["record_location"]["prefix_correct_before_query"] for r in part) / n,
                "record_error_locations": dict(Counter(r["record_location"]["category"] for r in part)),
                "diagnostic_native_agree_count": sum(r["diagnostic_native_agree"] for r in part),
                "diagnostic_native_comparable_count": comparable,
                "diagnostic_native_agreement_on_comparable": ratio(sum(r["diagnostic_native_agree"] for r in part), comparable),
                "diagnostic_ties": sum(r["margin"] == 0 for r in part),
                "native_unscored_validity": sum(r["semantic"]["validity_unscored"] for r in part),
                "native_unusable_records": sum(r["semantic"]["records_unusable"] for r in part),
                "token_decomposition_count": len(bool_parts),
                "full_boolean_sign_disagreements": sum(v["full_vs_boolean_sign_disagree"] for v in bool_parts),
                "boolean_token_D_mean": mean([q["boolean_token_D"] for q in qs if "boolean_token_D" in q]),
                "boolean_token_B_mean": mean([q["boolean_token_B"] for q in qs if "boolean_token_B" in q]),
                "comma_D_mean": mean([q["comma_D"] for q in qs if "comma_D" in q]),
                "comma_B_mean": mean([q["comma_B"] for q in qs if "comma_B" in q])}

    overall = summarize(items, quartets)
    by_position = {str(k): summarize([r for r in items if r["critical_step"] == k],
                                    [q for q in quartets if q["critical_step"] == k])
                   for k in sorted({r["critical_step"] for r in rows})}
    by_cell = {}
    for cell in CELLS:
        group = [r for r in items if r["cell"] == cell]
        by_cell[cell] = {"samples": len(group), "gold_valid": TRUTH[cell],
                         "margin_mean": mean([r["margin"] for r in group]),
                         "margin_median": statistics.median(r["margin"] for r in group),
                         "diagnostic_predictions": dict(Counter(r["diagnostic_prediction"] for r in group)),
                         "native_predictions": dict(Counter(r["native_prediction"] for r in group)),
                         "diagnostic_correct": sum(r["diagnostic_correct"] for r in group),
                         "semantic_validity_correct": sum(r["semantic"]["validity_correct"] for r in group)}
    return {"overall": overall, "by_position": by_position, "by_cell": by_cell,
            "quartets": quartets, "per_sample": items, "flagged_outputs": flagged}


def audit(run_dir, helper_dir):
    source_hashes = {}

    def record(path):
        source_hashes[str(path.resolve())] = sha256(path)

    run_file = run_dir / "run_config.json"
    saved = read_json(run_file)
    config = saved["configuration"]
    for name, key in ((RUNNER_FILE, "script_sha256"), (SCORER_FILE, "scorer_sha256")):
        if sha256(helper_dir / name) != config[key]:
            raise ValueError(f"Frozen helper hash mismatch: {name}; preserve original helpers")
        record(helper_dir / name)
    runner = load_module("a5_e1_audit_frozen_runner", helper_dir / RUNNER_FILE)
    scorer = load_module("a5_e1_audit_frozen_scorer", helper_dir / SCORER_FILE)
    if runner.object_hash(config) != saved["config_hash"]:
        raise ValueError("Run configuration hash mismatch")
    pilot_dir = Path(config["pilot_dir"])
    if sha256(pilot_dir / "manifest.json") != config["pilot_manifest_sha256"]:
        raise ValueError("Pilot manifest differs from evaluation run")
    if sha256(pilot_dir / "pilot.jsonl") != config["pilot_sha256"]:
        raise ValueError("Pilot dataset differs from evaluation run")
    _, rows = runner.load_pilot(pilot_dir, scorer)
    summary = read_json(run_dir / "summary.json")
    models = config["models"]
    if not models or len(models) != len(set(models)) or set(summary["completed_models"]) != set(models):
        raise ValueError("All planned models must be complete before this audit")
    if set(summary["models"]) != set(models) or summary["planned_models"] != models:
        raise ValueError("Summary model identities differ from configuration")
    for p in (run_file, run_dir / "summary.json", pilot_dir / "pilot.jsonl", pilot_dir / "manifest.json"):
        record(p)
    reports = {}
    reference_input_audit = None
    for model_id in models:
        folder = run_dir / model_id
        expected_paths = {folder / "samples" / f"{i:04d}.json" for i in range(len(rows))}
        if set((folder / "samples").glob("*.json")) != expected_paths:
            raise ValueError(f"Sample file count/indices differ: {model_id}")
        results = runner.load_completed(folder, rows, saved["config_hash"], model_id)
        for row in rows:
            if results[row["trace_id"]].get("trace_id") != row["trace_id"]:
                raise ValueError("Inner result trace_id mismatch")
        computed = runner.aggregate_results(rows, results, scorer)
        disk_metrics = read_json(folder / "metrics.json")
        # Runtime timing annotations are outside the score reproduction check.
        for key in ("strict_native", "semantic_native", "diagnostic", "quartets",
                    "position_slices_descriptive_only", "generation_limit_hits", "per_input_scoring"):
            if computed[key] != disk_metrics[key] or computed[key] != summary["models"][model_id][key]:
                raise ValueError(f"Original metric does not reproduce: {model_id}/{key}")
        input_audit = read_json(folder / "input_audit.json")
        if len(input_audit) != len(rows) or [r["trace_id"] for r in input_audit] != [r["trace_id"] for r in rows]:
            raise ValueError("Input audit IDs/order mismatch")
        if reference_input_audit is None:
            reference_input_audit = input_audit
        elif reference_input_audit != input_audit:
            raise ValueError("Prompt/token audits differ between models")
        for p in sorted(expected_paths):
            record(p)
        record(folder / "metrics.json")
        record(folder / "input_audit.json")
        reports[model_id] = analyze_model(model_id, rows, results, computed, scorer)
        print(f"Verified {model_id}: {len(results)}/{len(rows)}, original scores reproduced", flush=True)
    # Refuse a mixed snapshot if an input was edited during this short audit.
    for p, digest in source_hashes.items():
        if sha256(p) != digest:
            raise ValueError("Source file changed during audit: " + p)
    return {"status": "PASS_DESCRIPTIVE_AUDIT", "run_dir": str(run_dir),
            "run_config_hash": saved["config_hash"], "script_sha256": sha256(__file__),
            "models": reports, "source_sha256": source_hashes,
            "score_reproduction": "all original score fields reproduced; no metric replacement",
            "scope": {
                "pilot_only": True, "inference_performed": False, "new_threshold_fitted": False,
                "cell_order": list(CELLS), "ideal_pattern": "TFFT",
                "ties": "exact zero is not classified; remains incorrect in all-input accuracy",
                "prefix": "first k-1 records must be present and correct; later extras do not invalidate prefix alone",
                "separability": "label-assisted descriptive check min(valid margins)>max(invalid margins) within each quartet; NOT calibrated or held-out accuracy",
                "token_decomposition": "boolean and conditional-comma contributions to frozen two-token score; original full score remains primary",
                "position_slices": "different structures across positions; not a controlled causal length effect",
                "limitations": "descriptive 24-quartet pilot; no p-values, mechanistic claims, head selection or confirmatory evaluation"
            }}


def summary_text(report):
    lines = ["=== E1 SAVED-OUTPUT AUDIT ===",
             "Original scores reproduced. CPU only; no inference or threshold fitting.",
             "Cell order A_h0,A_h1,B_h0,B_h1; ideal=TFFT; 0=tie; ?=unscored.",
             "Q4/H2/R2/Sep are quartet counts. Sep is descriptive, not calibrated accuracy."]
    for model, r in report["models"].items():
        o = r["overall"]
        lines.append(f"{model}: diagAcc={100*o['diagnostic_accuracy_all']:.2f}% Q4={o['diagnostic_four_correct']}/{o['quartets']} "
                     f"H2={o['both_history_contrasts_positive']} R2={o['both_rule_contrasts_positive']} Sep={o['within_quartet_separable']} "
                     f"diag/native agree={o['diagnostic_native_agree_count']}/{o['diagnostic_native_comparable_count']}")
        lines.append("  diagnostic patterns=" + json.dumps(o["diagnostic_patterns"]) + " native=" + json.dumps(o["native_patterns"]))
        d_bool, b_bool = o["boolean_token_D_mean"], o["boolean_token_B_mean"]
        parts = f"boolD={d_bool:.3f} boolB={b_bool:.3f}" if d_bool is not None else "token parts unavailable"
        lines.append(f"  {parts} full/bool sign changes={o['full_boolean_sign_disagreements']}/{o['token_decomposition_count']} "
                     f"unscoredV={o['native_unscored_validity']} unusableR={o['native_unusable_records']}")
    lines += ["--- By critical position (different structure groups; descriptive only) ---",
              "model step D B diagAcc SemV SemR prefixOK Q4 Sep"]
    for model, r in report["models"].items():
        for step, s in r["by_position"].items():
            lines.append(f"{model} {step} {s['D_mean']:.3f} {s['B_mean']:.3f} "
                         f"{100*s['diagnostic_accuracy_all']:.2f} {100*s['semantic_validity_accuracy_all']:.2f} "
                         f"{100*s['semantic_records_accuracy_all']:.2f} {100*s['prefix_correct_before_query_all']:.2f} "
                         f"{s['diagnostic_four_correct']}/{s['quartets']} {s['within_quartet_separable']}/{s['quartets']}")
    lines += ["H2: both history contrasts >0; R2: both rule contrasts >0.",
              "Full raw unscorable outputs: flagged_outputs.json; all four-cell details: report.json."]
    return "\n".join(lines) + "\n"


def self_test():
    cases = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        cases.append(name)

    q = quartet_detail(dict(zip(CELLS, (2., -2., -2., 2.))))
    check("ideal_truth_table", q["pattern"] == "TFFT" and q["D"] == 4 and q["correct_cells"] == 4)
    q = quartet_detail(dict(zip(CELLS, (5., 1., 1., 5.))))
    check("offset_preserves_D_but_changes_decisions", q["D"] == 4 and q["B"] == 3 and q["correct_cells"] == 2 and q["within_quartet_separable"])
    q = quartet_detail(dict.fromkeys(CELLS, 3.))
    check("all_accept_no_discrimination", q["D"] == 0 and q["correct_cells"] == 2 and not q["within_quartet_separable"])
    q = quartet_detail(dict(zip(CELLS, (2., 2., -2., -2.))))
    check("rule_only_not_joint_solution", q["D"] == 0 and not q["both_history_contrasts_positive"] and not q["both_rule_contrasts_positive"])
    q = quartet_detail(dict(zip(CELLS, (2., -2., 2., -2.))))
    check("history_only_not_joint_solution", q["D"] == 0 and not q["both_history_contrasts_positive"] and not q["both_rule_contrasts_positive"])
    q = quartet_detail(dict.fromkeys(CELLS, 0.))
    check("zero_ties_are_not_correct", q["correct_cells"] == 0 and q["pattern"] == "0000")
    q = quartet_detail(dict(zip(CELLS, (4., 1., 3., 2.))))
    check("positive_mean_D_does_not_prove_all_contrasts", q["D"] == 1 and not q["both_history_contrasts_positive"] and not q["within_quartet_separable"])
    result = {"margin": -1., "logp_true": -4., "logp_false": -3., "candidate_details": {
        "true,": {"token_ids": [1866, 11], "token_logps": [-1., -3.], "sum_logp": -4.},
        "false,": {"token_ids": [3849, 11], "token_logps": [-2., -1.], "sum_logp": -3.}}}
    p = token_parts(result)
    check("comma_can_flip_full_candidate_sign", p["boolean_token_margin"] == 1 and p["comma_conditional_margin"] == -2 and p["full_vs_boolean_sign_disagree"])
    row = {"critical_step": 2, "label": {"state_changes": [{"step": 1, "from": "S0", "to": "S1"}]}}
    extra = row["label"]["state_changes"] + [{"step": 2, "from": "S1", "to": "S2"}]
    check("later_extra_does_not_erase_correct_prefix", record_location(row, extra)["prefix_correct_before_query"])
    check("empty_prefix_records_fail_nonempty_required_prefix", record_location(row, [])["category"] == "prefix_incomplete_before_query")
    check("missing_records_remain_in_denominator", not record_location(row, None)["prefix_correct_before_query"])
    check("unknown_not_false", verdict(None) == "?" and verdict(False) == "F")
    print(f"Audit self-tests: {len(cases)}/{len(cases)} PASS (constructed cases, no model results)")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--helper-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    tests = self_test()
    if args.self_test:
        return 0
    if args.run_dir is None:
        parser.error("--run-dir is required unless --self-test is used")
    report = audit(args.run_dir.resolve(), args.helper_dir.resolve())
    report["self_tests"] = tests
    # Create a fresh destination only after the read-only verification succeeds.
    out = Path(tempfile.mkdtemp(prefix="e1_audit_", dir=str(args.run_dir.resolve().parent)))
    flagged = [v for r in report["models"].values() for v in r["flagged_outputs"]]
    for name, obj in (("report.json", report), ("flagged_outputs.json", flagged),
                      ("source_sha256.json", report["source_sha256"])):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    text = summary_text(report) + "Saved: " + str(out) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, AssertionError, TypeError) as exc:
        print(f"AUDIT STOPPED: {type(exc).__name__}: {exc}\nOriginal pilot results were not modified.", file=sys.stderr)
        raise SystemExit(1)
