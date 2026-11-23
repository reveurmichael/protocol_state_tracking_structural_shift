"""CPU-only paired audit of E1c, preserving the predeclared comparison.

Primary: state_hint versus initial_hint, with identical full-history targets.
Secondary: each hint versus the frozen no-hint pilot. All six runs and all 96
cells remain included. No inference, thresholds, p-values or head selection.
Keep earlier A5 scripts beside this file. Outputs use a fresh sibling folder.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile


AUDITOR = "A5_E1_analyze_pilot.py"
RUNNER = "A5_E1_run_pilot_v2.py"
SCORER = "A5_E0_2b_score_audit.py"
BUILDER = "A5_E1_build_pilot.py"
HINT_BUILDER = "A5_E1_build_history_hints.py"
LOOKUP_COMPARATOR = "A5_E1_compare_lookup.py"
CONDITIONS = ("no_hint", "initial_hint", "state_hint")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def correctness_pairs(pairs):
    counts = Counter({"both_correct": 0, "wrong_to_correct": 0,
                      "correct_to_wrong": 0, "both_wrong": 0})
    for before, after in pairs:
        if type(before) is not bool or type(after) is not bool:
            raise ValueError("Correctness must be explicit Boolean; failures must not be dropped")
        key = ("both_correct" if before and after else "wrong_to_correct" if after else
               "correct_to_wrong" if before else "both_wrong")
        counts[key] += 1
    n = sum(counts.values())
    return {"count": n, **dict(counts),
            "before_accuracy_all": (counts["both_correct"] + counts["correct_to_wrong"]) / n if n else None,
            "after_accuracy_all": (counts["both_correct"] + counts["wrong_to_correct"]) / n if n else None,
            "delta_percentage_points": 100 * (counts["wrong_to_correct"] - counts["correct_to_wrong"]) / n if n else None}


def record_judgment_categories(items):
    counts = Counter({"records_correct_judgment_correct": 0, "records_correct_judgment_wrong": 0,
                      "records_correct_judgment_unscored": 0, "records_wrong_judgment_correct": 0,
                      "records_wrong_judgment_wrong": 0, "records_wrong_judgment_unscored": 0})
    by_gold = {"valid": Counter(), "invalid": Counter()}
    for item in items:
        sem = item["semantic"]
        judgment = "unscored" if sem["validity_unscored"] else "correct" if sem["validity_correct"] else "wrong"
        key = ("records_correct" if sem["records_correct"] else "records_wrong") + "_judgment_" + judgment
        counts[key] += 1
        by_gold["valid" if item["gold_valid"] else "invalid"][key] += 1
    return {"count": len(items), "counts": dict(counts), "by_gold": {k: dict(v) for k, v in by_gold.items()}}


def condition_summary(items, quartets):
    n = len(items)
    sems = [x["semantic"] for x in items]
    token_items = [x for x in items if x["token_parts"]["available"]]
    out = {
        "samples": n, "quartets": len(quartets),
        "gold_valid_count": sum(x["gold_valid"] for x in items),
        "gold_invalid_count": sum(not x["gold_valid"] for x in items),
        "validity_accuracy_all": sum(x["validity_correct"] for x in sems) / n,
        "strict_complete_accuracy_all": sum(x["strict_complete_correct"] for x in items) / n,
        "records_accuracy_all": sum(x["records_correct"] for x in sems) / n,
        "joint_accuracy_all": sum(x["joint_correct"] for x in sems) / n,
        "false_rejections": sum(x["false_rejection"] for x in sems),
        "false_acceptances": sum(x["false_acceptance"] for x in sems),
        "unscored_validity": sum(x["validity_unscored"] for x in sems),
        "unusable_records": sum(x["records_unusable"] for x in sems),
        "native_predictions": dict(Counter(x["native_prediction"] for x in items)),
        "record_judgment": record_judgment_categories(items),
        "D_mean": statistics.mean(q["D"] for q in quartets),
        "B_mean": statistics.mean(q["B"] for q in quartets),
        "diagnostic_accuracy_all": sum(x["diagnostic_correct"] for x in items) / n,
        "diagnostic_Q4_count": sum(q["diagnostic_all_four_correct"] for q in quartets),
        "native_validity_Q4_count": sum(q["native_validity_all_four_correct"] for q in quartets),
        "within_quartet_separable_count": sum(q["within_quartet_separable"] for q in quartets),
        "prefix_record_correct_all": sum(x["record_location"]["prefix_correct_before_query"] for x in items) / n,
        "token_decomposition_count": len(token_items),
        "full_boolean_sign_disagreements": sum(x["token_parts"]["full_vs_boolean_sign_disagree"] for x in token_items),
    }
    for field in ("boolean_token_D", "boolean_token_B"):
        vals = [q[field] for q in quartets if field in q]
        out[field + "_mean"] = statistics.mean(vals) if vals else None
        out[field + "_quartets"] = len(vals)
    return out


def paired_summary(pairs):
    result = {"count": len(pairs)}
    fields = {"validity": lambda x: x["semantic"]["validity_correct"],
              "strict_complete": lambda x: x["strict_complete_correct"],
              "records": lambda x: x["semantic"]["records_correct"],
              "joint": lambda x: x["semantic"]["joint_correct"],
              "diagnostic": lambda x: x["diagnostic_correct"]}
    for field, getter in fields.items():
        result[field] = correctness_pairs([(getter(a), getter(b)) for a, b in pairs])
    result["native_prediction_transitions"] = dict(Counter(a["native_prediction"] + "->" + b["native_prediction"] for a, b in pairs))
    result["by_gold"] = {}
    for gold, title in ((True, "valid"), (False, "invalid")):
        part = [(a, b) for a, b in pairs if a["gold_valid"] is gold]
        result["by_gold"][title] = {"count": len(part),
            "validity": correctness_pairs([(a["semantic"]["validity_correct"], b["semantic"]["validity_correct"]) for a, b in part]),
            "native_prediction_transitions": dict(Counter(a["native_prediction"] + "->" + b["native_prediction"] for a, b in part))}
    shifts = [b["margin"] - a["margin"] for a, b in pairs]
    result["full_candidate_margin_shifts"] = {"positive": sum(v > 0 for v in shifts),
        "zero": sum(v == 0 for v in shifts), "negative": sum(v < 0 for v in shifts),
        "mean": statistics.mean(shifts) if shifts else None}
    result["new_records_correct_judgment_wrong"] = sum(
        b["semantic"]["records_correct"] and not b["semantic"]["validity_correct"] and not b["semantic"]["validity_unscored"]
        and not (a["semantic"]["records_correct"] and not a["semantic"]["validity_correct"] and not a["semantic"]["validity_unscored"])
        for a, b in pairs)
    return result


def compare_model(model, source_rows, rows_by_condition, analyses, result_maps):
    item_maps, row_maps, q_maps = {}, {}, {}
    for c in CONDITIONS:
        rows = rows_by_condition[c]
        row_maps[c] = {r["trace_id"] if c == "no_hint" else r["source_trace_id"]: r for r in rows}
        item_by_tid = {x["trace_id"]: x for x in analyses[c]["per_sample"]}
        item_maps[c] = {sid: item_by_tid[r["trace_id"]] for sid, r in row_maps[c].items()}
        q_by_gid = {q["quartet_id"]: q for q in analyses[c]["quartets"]}
        q_maps[c] = {r["quartet_id"] if c == "no_hint" else r["source_quartet_id"]: q_by_gid[r["quartet_id"]] for r in rows}
    sids = [r["trace_id"] for r in source_rows]
    expected = set(sids)
    if any(set(m) != expected for m in item_maps.values()):
        raise ValueError("Incomplete three-condition source-ID pairing")
    summaries = {c: condition_summary(list(item_maps[c].values()), list(q_maps[c].values())) for c in CONDITIONS}
    contrasts = {}
    for title, before, after in (("state_vs_initial", "initial_hint", "state_hint"),
                                  ("initial_vs_no_hint", "no_hint", "initial_hint"),
                                  ("state_vs_no_hint", "no_hint", "state_hint")):
        contrasts[title] = paired_summary([(item_maps[before][sid], item_maps[after][sid]) for sid in sids])
        contrasts[title].update(before_condition=before, after_condition=after,
            delta_D=summaries[after]["D_mean"] - summaries[before]["D_mean"],
            delta_B=summaries[after]["B_mean"] - summaries[before]["B_mean"])
    by_position = {}
    for k in sorted({r["critical_step"] for r in source_rows}):
        ids = [r["trace_id"] for r in source_rows if r["critical_step"] == k]
        by_position[str(k)] = paired_summary([(item_maps["initial_hint"][sid], item_maps["state_hint"][sid]) for sid in ids])
    group_ids = list(dict.fromkeys(r["quartet_id"] for r in source_rows))
    group_results = []
    for gid in group_ids:
        rows = [r for r in source_rows if r["quartet_id"] == gid]
        ids = [r["trace_id"] for r in rows]
        a, b = q_maps["initial_hint"][gid], q_maps["state_hint"][gid]
        deltas = {cell: b["cell_margins"][cell] - a["cell_margins"][cell] for cell in a["cell_margins"]}
        group_results.append({"source_quartet_id": gid, "source_critical_step": rows[0]["critical_step"],
            "primary_paired": paired_summary([(item_maps["initial_hint"][sid], item_maps["state_hint"][sid]) for sid in ids]),
            "D_initial": a["D"], "D_state": b["D"], "delta_D": b["D"] - a["D"],
            "B_initial": a["B"], "B_state": b["B"], "delta_B": b["B"] - a["B"],
            "cell_margin_changes": deltas,
            "all_four_margins_shift_positive": all(v > 0 for v in deltas.values()),
            "all_four_margins_shift_negative": all(v < 0 for v in deltas.values()),
            "initial_pattern": a["pattern"], "state_pattern": b["pattern"]})
    cases = []
    input_pairs = []
    for source in source_rows:
        sid = source["trace_id"]
        a, b = item_maps["initial_hint"][sid], item_maps["state_hint"][sid]
        reasons = []
        if a["strict_complete_correct"] and not b["strict_complete_correct"]:
            reasons.append("complete_output_correct_to_wrong")
        if b["semantic"]["records_correct"] and not b["semantic"]["validity_correct"]:
            reasons.append("state_hint_records_correct_judgment_unscored" if b["semantic"]["validity_unscored"] else "state_hint_records_correct_judgment_wrong")
        if a["native_prediction"] != b["native_prediction"]:
            reasons.append("native_judgment_changed")
        compact = {"source_trace_id": sid, "source_quartet_id": source["quartet_id"],
                   "source_critical_step": source["critical_step"], "gold_valid": source["label"]["is_valid"],
                   "conditions": {c: item_maps[c][sid] for c in CONDITIONS}}
        input_pairs.append(compact)
        if reasons:
            cases.append({"model_id": model, "source_trace_id": sid, "reasons": reasons,
                "label": source["label"], "critical_step": source["critical_step"],
                "state_note": {"after_events": row_maps["state_hint"][sid]["hint_after_events"], "state": row_maps["state_hint"][sid]["hint_state"]},
                "initial_hint_raw": result_maps["initial_hint"][row_maps["initial_hint"][sid]["trace_id"]]["raw_prediction"],
                "state_hint_raw": result_maps["state_hint"][row_maps["state_hint"][sid]["trace_id"]]["raw_prediction"],
                "initial_semantic": a["semantic"], "state_semantic": b["semantic"],
                "initial_hint_input": row_maps["initial_hint"][sid]["messages"][1]["content"],
                "state_hint_input": row_maps["state_hint"][sid]["messages"][1]["content"]})
    return {"conditions": summaries, "contrasts": contrasts, "primary_by_position_descriptive": by_position,
            "protocol_pairs": group_results, "input_pairs": input_pairs, "cases": cases}


def run_audit(hint_dir, helper_dir):
    auditor = load_module("hint_compare_auditor", helper_dir / AUDITOR)
    runner = load_module("hint_compare_runner", helper_dir / RUNNER)
    scorer = load_module("hint_compare_scorer", helper_dir / SCORER)
    builder = load_module("hint_compare_builder", helper_dir / BUILDER)
    hints = load_module("hint_compare_hint_builder", helper_dir / HINT_BUILDER)
    old_comparator = load_module("hint_compare_config_helper", helper_dir / LOOKUP_COMPARATOR)
    design_path = hint_dir / "design.json"
    design = read_json(design_path)
    if design.get("status") != "PASS_ALL_CHECKS" or design.get("stage") != "E1c_full_history_paired_state_hints":
        raise ValueError("Expected completed E1c data checks")
    if auditor.sha256(helper_dir / HINT_BUILDER) != design["script_sha256"]:
        raise ValueError("Hint builder differs from frozen dataset design")
    source_binding = design["source"]
    previous_path = Path(source_binding["comparison_report"])
    if auditor.sha256(previous_path) != source_binding["comparison_sha256"]:
        raise ValueError("Previous paired comparison changed")
    previous = read_json(previous_path)
    if previous.get("status") != "PASS_DESCRIPTIVE_PAIRED_COMPARISON" or previous["script_sha256"] != auditor.sha256(helper_dir / LOOKUP_COMPARATOR):
        raise ValueError("Previous comparison/helper identity mismatch")
    for path, digest in previous["source_sha256"].items():
        if auditor.sha256(path) != digest:
            raise ValueError("Previously frozen result changed: " + path)
    original = source_binding["original"]
    source_run = Path(original["run_dir"])
    if source_run.resolve() != Path(previous["source_run"]).resolve():
        raise ValueError("Baseline run binding mismatch")
    if auditor.sha256(source_run / "run_config.json") != original["run_config_sha256"]:
        raise ValueError("No-hint configuration changed")
    run_dirs = {"no_hint": source_run, **{c: hint_dir / (c + "_behavior") for c in hints.CONDITIONS}}
    configs, rows, manifests, audits = {}, {}, {}, {}
    hashes = dict(previous["source_sha256"])
    for path in (design_path, previous_path, hint_dir / "pairs.json"):
        hashes[str(path.resolve())] = auditor.sha256(path)
    if auditor.sha256(hint_dir / "pairs.json") != design["pairs_sha256"]:
        raise ValueError("Frozen pair map changed")
    for c in CONDITIONS:
        saved = read_json(run_dirs[c] / "run_config.json")
        configs[c] = saved
        pilot_dir = Path(saved["configuration"]["pilot_dir"])
        if c != "no_hint":
            if pilot_dir.resolve() != (hint_dir / c).resolve():
                raise ValueError("Hint evaluation used a different dataset directory: " + c)
            expected = design["datasets"][c]
            if auditor.sha256(pilot_dir / "pilot.jsonl") != expected["sha256"] or auditor.sha256(pilot_dir / "manifest.json") != expected["manifest_sha256"]:
                raise ValueError("Hint dataset/manifest differs from frozen design: " + c)
        manifests[c], rows[c] = runner.load_pilot(pilot_dir, scorer)
        if c != "no_hint":
            if manifests[c]["condition"] != c or manifests[c]["source"] != source_binding or manifests[c]["frozen_analysis_plan"] != design["frozen_analysis_plan"]:
                raise ValueError("Hint condition/source/analysis-plan binding mismatch")
            for name, digest in manifests[c]["helper_hashes"].items():
                if auditor.sha256(helper_dir / name) != digest:
                    raise ValueError("Frozen helper changed: " + name)
    if configs["no_hint"]["config_hash"] != original["run_config_hash"] or configs["no_hint"]["config_hash"] != previous["source_config_hash"]:
        raise ValueError("Source configuration identity mismatch")
    if set(configs["no_hint"]["configuration"]["models"]) != set(runner.MODEL_IDS):
        raise ValueError("Expected all six models")
    for c in hints.CONDITIONS:
        old_comparator.verify_config_match(configs["no_hint"]["configuration"], configs[c]["configuration"])
    arms = {c: rows[c] for c in hints.CONDITIONS}
    transformation = hints.validate_arms(rows["no_hint"], arms, builder)
    cross = hints.check_cross_condition_tokens(arms, {c: manifests[c]["tokenization"] for c in hints.CONDITIONS})
    if cross["status"] != "PASS" or cross != design["cross_condition_tokenization"]:
        raise ValueError("Cross-condition token audit does not reproduce")
    # Verify saved execution token counts, not merely the builder's metadata.
    actual_counts = {}
    for c in hints.CONDITIONS:
        inputs = read_json(run_dirs[c] / "base/input_audit.json")
        declared = {x["trace_id"]: x for x in manifests[c]["tokenization"]["details"]}
        source_ids = {r["trace_id"]: r["source_trace_id"] for r in rows[c]}
        if len(inputs) != 96 or {x["trace_id"] for x in inputs} != set(source_ids):
            raise ValueError("Actual input audit coverage differs")
        actual_counts[c] = {}
        for inp in inputs:
            d = declared[inp["trace_id"]]
            values = (inp["native_tokens"], inp["diagnostic_prefix_tokens"], inp["candidate_suffix_ids"])
            if values != (d["prompt_tokens"], d["diagnostic_prefix_tokens"], d["candidate_suffix_ids"]):
                raise ValueError("Executed token counts differ from declared matched input")
            actual_counts[c][source_ids[inp["trace_id"]]] = values
    if actual_counts["initial_hint"] != actual_counts["state_hint"]:
        raise ValueError("Actual token lengths differ between hint conditions")
    frozen_pairs = read_json(hint_dir / "pairs.json")
    arm_maps = {c: {r["source_trace_id"]: r for r in rows[c]} for c in hints.CONDITIONS}
    expected_pairs = [{"source_trace_id": r["trace_id"], "source_quartet_id": r["quartet_id"],
        "canonical_family_id": r["canonical_family_id"], "source_critical_step": r["critical_step"],
        **{c + "_trace_id": arm_maps[c][r["trace_id"]]["trace_id"] for c in hints.CONDITIONS}} for r in rows["no_hint"]]
    if frozen_pairs != expected_pairs:
        raise ValueError("Source pair map disagrees with actual evaluated inputs")
    for c in CONDITIONS:
        print("Reproducing " + c + " scores ...", flush=True)
        audits[c] = auditor.audit(run_dirs[c], helper_dir)
        hashes.update(audits[c]["source_sha256"])
    models = {}
    for model in runner.MODEL_IDS:
        result_maps = {c: runner.load_completed(run_dirs[c] / model, rows[c], configs[c]["config_hash"], model) for c in hints.CONDITIONS}
        models[model] = compare_model(model, rows["no_hint"], rows,
            {c: audits[c]["models"][model] for c in CONDITIONS}, result_maps)
    for name in (AUDITOR, RUNNER, SCORER, BUILDER, HINT_BUILDER, LOOKUP_COMPARATOR):
        hashes[str((helper_dir / name).resolve())] = auditor.sha256(helper_dir / name)
    for path, digest in hashes.items():
        if auditor.sha256(path) != digest:
            raise ValueError("Source changed while audit was running: " + path)
    return {"status": "PASS_DESCRIPTIVE_HINT_COMPARISON", "script_sha256": auditor.sha256(__file__),
            "hint_dir": str(hint_dir), "run_dirs": {k: str(v) for k, v in run_dirs.items()},
            "frozen_analysis_plan": design["frozen_analysis_plan"], "transformation_checks": transformation,
            "actual_token_lengths_match": True, "models": models, "source_sha256": hashes,
            "scope": ["Primary contrast state_hint vs initial_hint; fixed matched full histories and exact answers",
                      "All 96 cells and all six models retained; 24 source protocol groups, not 96 independent protocols",
                      "No inference, threshold fitting, significance tests, bootstrap intervals, model/head selection",
                      "Record/judgment cross-tab and judgment flips are descriptive error diagnostics; not separate neural modules",
                      "B shift describes these inputs/readout; it does not prove a universal or purely additive bias mechanism",
                      "State hints deliberately provide oracle information; D in that condition is not autonomous history tracking",
                      "Negative results do not distinguish ignored hints from misused hints, decoding effects or other computation failures",
                      "This is an exploratory pilot extension; do not call it an independent confirmatory result"]}


def summary_text(report):
    lines = ["=== E1c PAIRED HINT AUDIT ===", "All scores reproduced; actual token lengths matched; all 96 cells paired per model.",
             "Primary contrast: state_hint minus initial_hint. Accuracy deltas are percentage points.",
             "model dV dEM V_W2C V_C2W EM_W2C EM_C2W FR_initial->state FA_initial->state"]
    for model, m in report["models"].items():
        p = m["contrasts"]["state_vs_initial"]
        a, b = m["conditions"]["initial_hint"], m["conditions"]["state_hint"]
        v, e = p["validity"], p["strict_complete"]
        lines.append(f"{model} {v['delta_percentage_points']:+.2f} {e['delta_percentage_points']:+.2f} "
                     f"{v['wrong_to_correct']} {v['correct_to_wrong']} {e['wrong_to_correct']} {e['correct_to_wrong']} "
                     f"{a['false_rejections']}->{b['false_rejections']}/48 {a['false_acceptances']}->{b['false_acceptances']}/48")
    lines += ["--- Direction and record/judgment disagreement ---",
              "model native_F->T native_T->F record_right_judgment_wrong_initial->state record_right_unscored_initial->state"]
    for model, m in report["models"].items():
        t = m["contrasts"]["state_vs_initial"]["native_prediction_transitions"]
        a, b = (m["conditions"][c]["record_judgment"]["counts"] for c in ("initial_hint", "state_hint"))
        lines.append(f"{model} {t.get('F->T', 0)} {t.get('T->F', 0)} "
                     f"{a['records_correct_judgment_wrong']}->{b['records_correct_judgment_wrong']} "
                     f"{a['records_correct_judgment_unscored']}->{b['records_correct_judgment_unscored']}")
    lines += ["--- Diagnostic scores (full candidate retained; Boolean token is secondary) ---",
              "model dD dB Q4_initial->state Sep_initial->state Boolean_dD Boolean_dB"]
    for model, m in report["models"].items():
        a, b = (m["conditions"][c] for c in ("initial_hint", "state_hint"))
        def diff(key):
            return f"{b[key]-a[key]:+.3f}" if b[key] is not None and a[key] is not None else "NA"
        lines.append(f"{model} {diff('D_mean')} {diff('B_mean')} "
                     f"{a['diagnostic_Q4_count']}->{b['diagnostic_Q4_count']}/24 "
                     f"{a['within_quartet_separable_count']}->{b['within_quartet_separable_count']}/24 "
                     f"{diff('boolean_token_D_mean')} {diff('boolean_token_B_mean')}")
    lines += ["--- Source position strata: descriptive, not isolated length effects ---", "model step dV dEM"]
    for model, m in report["models"].items():
        for k, p in m["primary_by_position_descriptive"].items():
            lines.append(f"{model} {k} {p['validity']['delta_percentage_points']:+.2f} {p['strict_complete']['delta_percentage_points']:+.2f}")
    lines += ["Raw changed-judgment and record/judgment cases: cases.json.",
              "No-hint secondary comparisons and all per-protocol/input results: report.json.",
              "Pilot description only; no inference or mechanistic/confirmatory claim."]
    return "\n".join(lines) + "\n"


def self_test():
    p = correctness_pairs([(True, True), (False, True), (True, False), (False, False)])
    assert p["count"] == 4 and p["delta_percentage_points"] == 0 and p["wrong_to_correct"] == p["correct_to_wrong"] == 1
    items = [{"gold_valid": False, "semantic": {"records_correct": True, "validity_correct": False, "validity_unscored": False}},
             {"gold_valid": True, "semantic": {"records_correct": True, "validity_correct": False, "validity_unscored": True}},
             {"gold_valid": True, "semantic": {"records_correct": False, "validity_correct": True, "validity_unscored": False}}]
    c = record_judgment_categories(items)
    assert c["counts"]["records_correct_judgment_wrong"] == 1
    assert c["counts"]["records_correct_judgment_unscored"] == 1
    assert c["counts"]["records_wrong_judgment_correct"] == 1 and sum(c["counts"].values()) == 3
    assert c["by_gold"]["invalid"]["records_correct_judgment_wrong"] == 1
    print("Hint-comparison self-tests: PASS (pair direction, fixed denominators, wrong/unscored separation)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hint-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return 0
    if args.hint_dir is None:
        parser.error("--hint-dir is required")
    folder = args.hint_dir.resolve()
    report = run_audit(folder, Path(__file__).resolve().parent)
    out = Path(tempfile.mkdtemp(prefix="e1c_hint_audit_", dir=str(folder.parent)))
    cases = [x for m in report["models"].values() for x in m["cases"]]
    for name, obj in (("report.json", report), ("cases.json", cases), ("source_sha256.json", report["source_sha256"])):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    text = summary_text(report) + "Saved: " + str(out) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, AssertionError, TypeError, ImportError) as exc:
        print(f"HINT COMPARISON STOPPED: {type(exc).__name__}: {exc}\nOriginal datasets and results were not modified.", file=sys.stderr)
        raise SystemExit(1)
