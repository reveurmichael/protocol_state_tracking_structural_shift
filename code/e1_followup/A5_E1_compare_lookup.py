"""Read-only paired comparison of A5 historical-input and oracle-state lookup runs.

No GPU, inference, fitted thresholds or score replacement. Reproduce both runs
with the frozen scorer, verify model identities and the declared data mapping,
then compare all 96 source-linked inputs per model. Reports are descriptive
pilot results. Oracle lookup both supplies state and removes history, so its
improvement is not an isolated memory/length effect or original-task repair.

Keep the earlier A5 scripts in this directory. Only --lookup-run is needed;
the exact source run is resolved from the lookup dataset's frozen manifest.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile


AUDITOR = "A5_E1_analyze_pilot.py"
RUNNER = "A5_E1_run_pilot_v2.py"
SCORER = "A5_E0_2b_score_audit.py"
BUILDER = "A5_E1_build_pilot.py"
LOOKUP_BUILDER = "A5_E1_build_lookup_control.py"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def paired_counts(pairs):
    c = Counter({"both_correct": 0, "wrong_to_correct": 0,
                 "correct_to_wrong": 0, "both_wrong": 0})
    for old, new in pairs:
        if type(old) is not bool or type(new) is not bool:
            raise ValueError("Paired correctness must be explicit Boolean")
        key = ("both_correct" if old and new else "wrong_to_correct" if new else
               "correct_to_wrong" if old else "both_wrong")
        c[key] += 1
    n = sum(c.values())
    return {"count": n, **dict(c),
            "source_accuracy_all": (c["both_correct"] + c["correct_to_wrong"]) / n if n else None,
            "lookup_accuracy_all": (c["both_correct"] + c["wrong_to_correct"]) / n if n else None,
            "delta_percentage_points": 100 * (c["wrong_to_correct"] - c["correct_to_wrong"]) / n if n else None}


def record_error_flags(row, records):
    """Descriptive flags, not inferred causes; overlapping flags are explicit."""
    gold = row["label"]
    if records is None:
        return ["records_unusable"]
    if records == gold["state_changes"]:
        return []
    if not gold["is_valid"]:
        # In this auxiliary task an illegal first event has no valid transitions.
        return ["records_emitted_for_invalid_first_event"]
    if not records:
        return ["missing_valid_transition"]
    flags = []
    if len(records) != 1:
        flags.append("extra_records_in_one_event_task")
    expected, first = gold["state_changes"][0], records[0]
    for key, name in (("step", "wrong_step_number"), ("from", "wrong_from_state"), ("to", "wrong_to_state")):
        if first[key] != expected[key]:
            flags.append(name)
    if not flags:
        raise ValueError("Record mismatch without an explanatory structural flag")
    return flags


def verify_config_match(old, new):
    # Pilot locations and sample IDs deliberately differ. All model/readout
    # settings below must match. Ignore file mtimes but require weight hashes.
    keys = ("script_sha256", "runtime_sha256", "scorer_sha256", "small_model_files",
            "models", "packages", "expected_attention_backend", "quantization",
            "generation_config", "max_length", "max_new_tokens", "do_sample",
            "seed_for_runtime", "e0_report_sha256", "no_hooks", "score_policy")
    for key in keys:
        if old[key] != new[key]:
            raise ValueError("Source/lookup model or measurement configuration differs: " + key)
    for key in ("base_weights", "adapters"):
        def identities(cfg):
            fields = ("sha256", "bytes") if key == "base_weights" else ("weight_sha256", "config_sha256")
            return {name: {k: item[k] for k in fields} for name, item in cfg[key].items()}
        if identities(old) != identities(new):
            raise ValueError("Source/lookup weight identity differs: " + key)
    return {"status": "PASS", "settings_checked": list(keys), "weight_content_identities_match": True}


def summarize_pairs(items):
    n = len(items)
    native = paired_counts([(x["source_semantic"]["validity_correct"], x["lookup_semantic"]["validity_correct"]) for x in items])
    diagnostic = paired_counts([(x["source_diagnostic_correct"], x["lookup_diagnostic_correct"]) for x in items])
    nv = sum(x["gold_valid"] for x in items)
    ni = n - nv
    result = {"count": n, "gold_valid_count": nv, "gold_invalid_count": ni,
              "native_validity_paired": native, "diagnostic_validity_paired": diagnostic,
              "native_by_gold": {}, "prediction_transitions_by_gold": {}}
    for gold, title in ((True, "gold_valid"), (False, "gold_invalid")):
        part = [x for x in items if x["gold_valid"] is gold]
        result["native_by_gold"][title] = paired_counts([(x["source_semantic"]["validity_correct"], x["lookup_semantic"]["validity_correct"]) for x in part])
        result["prediction_transitions_by_gold"][title] = dict(Counter(x["source_native_prediction"] + "->" + x["lookup_native_prediction"] for x in part))
    for which in ("source", "lookup"):
        sems = [x[which + "_semantic"] for x in items]
        result[which + "_native"] = {
            "false_rejections": sum(x["false_rejection"] for x in sems),
            "false_acceptances": sum(x["false_acceptance"] for x in sems),
            "unscored_validity": sum(x["validity_unscored"] for x in sems),
            "unscored_on_valid": sum(x[which + "_semantic"]["validity_unscored"] for x in items if x["gold_valid"]),
            "unscored_on_invalid": sum(x[which + "_semantic"]["validity_unscored"] for x in items if not x["gold_valid"]),
            "record_accuracy_all_within_this_task": sum(x["records_correct"] for x in sems) / n,
            "joint_accuracy_all_within_this_task": sum(x["joint_correct"] for x in sems) / n,
            "strict_complete_accuracy_all_within_this_task": sum(x[which + "_strict_complete"] for x in items) / n,
        }
    both = [x for x in items if x["source_boolean_correct"] is not None and x["lookup_boolean_correct"] is not None]
    result["boolean_token_scored_pairs"] = len(both)
    result["boolean_token_paired"] = paired_counts([(x["source_boolean_correct"], x["lookup_boolean_correct"]) for x in both])
    result["boolean_token_scope"] = "secondary readout; coverage explicitly reported, never substitutes missing original scores"
    bad = [x for x in items if x["lookup_semantic"]["validity_correct"] and not x["lookup_semantic"]["records_correct"]]
    result["lookup_correct_validity_wrong_records"] = {
        "count": len(bad), "on_gold_valid": sum(x["gold_valid"] for x in bad),
        "on_gold_invalid": sum(not x["gold_valid"] for x in bad),
        "overlapping_error_flags": dict(Counter(flag for x in bad for flag in x["lookup_record_error_flags"])),
    }
    return result


def compare_model(model, old_rows, new_rows, old_analysis, new_analysis, new_results, scorer, auditor):
    old_by_id = {r["trace_id"]: r for r in old_rows}
    old_items = {r["trace_id"]: r for r in old_analysis["per_sample"]}
    new_items = {r["trace_id"]: r for r in new_analysis["per_sample"]}
    old_q = {q["quartet_id"]: q for q in old_analysis["quartets"]}
    new_q = {q["quartet_id"]: q for q in new_analysis["quartets"]}
    pairs, examples = [], []
    for row in new_rows:
        sid, nid = row["source_trace_id"], row["trace_id"]
        source, old, new = old_by_id[sid], old_items[sid], new_items[nid]
        value = new_results[nid]
        records = auditor.normalized_records(row, value["raw_prediction"], scorer)
        if (records == row["label"]["state_changes"]) != new["semantic"]["records_correct"]:
            raise ValueError("Record normalization disagrees with frozen scorer")
        flags = record_error_flags(row, records)
        def bool_correct(item):
            t = item["token_parts"]
            if not t["available"]:
                return None
            m = t["boolean_token_margin"]
            return (m > 0 and row["label"]["is_valid"]) or (m < 0 and not row["label"]["is_valid"])
        pair = {"model_id": model, "source_trace_id": sid, "lookup_trace_id": nid,
                "source_quartet_id": row["source_quartet_id"], "lookup_quartet_id": row["quartet_id"],
                "canonical_family_id": row["canonical_family_id"], "source_critical_step": row["source_critical_step"],
                "cell": old["cell"], "gold_valid": row["label"]["is_valid"],
                "source_semantic": old["semantic"], "lookup_semantic": new["semantic"],
                "source_native_prediction": old["native_prediction"], "lookup_native_prediction": new["native_prediction"],
                "source_diagnostic_correct": old["diagnostic_correct"], "lookup_diagnostic_correct": new["diagnostic_correct"],
                "source_boolean_correct": bool_correct(old), "lookup_boolean_correct": bool_correct(new),
                "source_margin": old["margin"], "lookup_margin": new["margin"],
                "source_strict_complete": old["strict_complete_correct"], "lookup_strict_complete": new["strict_complete_correct"],
                "source_record_prefix_correct": old["record_location"]["prefix_correct_before_query"],
                "lookup_record_error_flags": flags,
                "lookup_from_equals_old_initial_descriptive_only": bool(records and records[0]["from"] == source["protocol"]["initial_state"]),
                "lookup_from_equals_literal_S0_descriptive_only": bool(records and records[0]["from"] == "S0"),
            }
        pairs.append(pair)
        if flags or not new["semantic"]["validity_correct"] or not new["strict_complete_correct"]:
            examples.append({"model_id": model, "source_trace_id": sid, "lookup_trace_id": nid,
                "source_critical_step": row["source_critical_step"], "gold_valid": row["label"]["is_valid"],
                "native_prediction": new["native_prediction"], "validity_correct": new["semantic"]["validity_correct"],
                "records_correct": new["semantic"]["records_correct"], "record_error_flags": flags,
                "source_initial_state": source["protocol"]["initial_state"],
                "supplied_lookup_state": row["protocol"]["initial_state"], "query_event": row["trace_events"][0],
                "lookup_gold": row["label"], "lookup_raw_prediction": value["raw_prediction"],
                "strict_score": scorer.score_one(row["label"], value["raw_prediction"]),
                "lookup_input": row["messages"][1]["content"]})
    groups = defaultdict(list)
    for row in pairs:
        groups[row["source_quartet_id"]].append(row)
    protocol_results = []
    for gid, group in groups.items():
        if len(group) != 4 or len({x["lookup_quartet_id"] for x in group}) != 1:
            raise ValueError("Pairing split a four-cell protocol group")
        oq, nq = old_q[gid], new_q[group[0]["lookup_quartet_id"]]
        protocol_results.append({"source_quartet_id": gid, "source_critical_step": group[0]["source_critical_step"],
            "native_validity": paired_counts([(x["source_semantic"]["validity_correct"], x["lookup_semantic"]["validity_correct"]) for x in group]),
            "source_history_D": oq["D"], "lookup_explicit_state_D": nq["D"],
            "source_B": oq["B"], "lookup_B": nq["B"],
            "source_diagnostic_Q4": oq["diagnostic_all_four_correct"], "lookup_diagnostic_Q4": nq["diagnostic_all_four_correct"],
            "source_native_validity_Q4": oq["native_validity_all_four_correct"], "lookup_native_validity_Q4": nq["native_validity_all_four_correct"],
            "source_separable": oq["within_quartet_separable"], "lookup_separable": nq["within_quartet_separable"],
            "source_pattern": oq["pattern"], "lookup_pattern": nq["pattern"],
            "source_boolean_D": oq.get("boolean_token_D"), "lookup_boolean_D": nq.get("boolean_token_D")})
    summary = summarize_pairs(pairs)
    for which, analysis in (("source", old_analysis), ("lookup", new_analysis)):
        o = analysis["overall"]
        summary[which + "_diagnostic"] = {
            "D": o["D_mean"], "D_interpretation": "history sensitivity" if which == "source" else "explicit-state lookup sensitivity",
            "B": o["B_mean"], "accuracy_all": o["diagnostic_accuracy_all"],
            "Q4_count": o["diagnostic_four_correct"], "quartets": o["quartets"],
            "separable_quartets": o["within_quartet_separable"],
            "native_validity_Q4_count": o["native_validity_all_four_correct"],
            "boolean_D": o["boolean_token_D_mean"], "boolean_B": o["boolean_token_B_mean"],
            "full_boolean_sign_disagreements": o["full_boolean_sign_disagreements"],
            "token_decomposition_count": o["token_decomposition_count"],
            "diagnostic_native_agree_count": o["diagnostic_native_agree_count"],
            "diagnostic_native_comparable_count": o["diagnostic_native_comparable_count"],
        }
    return {"summary": summary,
            "by_source_position_descriptive_only": {str(k): summarize_pairs([x for x in pairs if x["source_critical_step"] == k])
                 for k in sorted({x["source_critical_step"] for x in pairs})},
            "protocol_pairs": protocol_results, "input_pairs": pairs, "lookup_error_cases": examples}


def run_comparison(lookup_run, helper_dir):
    auditor = load_module("lookup_compare_auditor", helper_dir / AUDITOR)
    runner = load_module("lookup_compare_runner", helper_dir / RUNNER)
    scorer = load_module("lookup_compare_scorer", helper_dir / SCORER)
    builder = load_module("lookup_compare_builder", helper_dir / BUILDER)
    lookup_builder = load_module("lookup_compare_transform", helper_dir / LOOKUP_BUILDER)
    new_saved = read_json(lookup_run / "run_config.json")
    new_cfg = new_saved["configuration"]
    new_pilot = Path(new_cfg["pilot_dir"])
    manifest = read_json(new_pilot / "manifest.json")
    if manifest.get("stage") != "E1b_oracle_current_state_lookup_pilot":
        raise ValueError("Lookup run is not the declared oracle-state auxiliary condition")
    if auditor.sha256(helper_dir / LOOKUP_BUILDER) != manifest["script_sha256"]:
        raise ValueError("Lookup builder changed since dataset construction")
    for name, digest in manifest["helper_hashes"].items():
        if auditor.sha256(helper_dir / name) != digest:
            raise ValueError("Frozen helper changed: " + name)
    binding = manifest["source"]
    source_run = Path(binding["run_dir"])
    old_saved = read_json(source_run / "run_config.json")
    old_cfg = old_saved["configuration"]
    if auditor.sha256(source_run / "run_config.json") != binding["run_config_sha256"] or old_saved["config_hash"] != binding["run_config_hash"]:
        raise ValueError("Lookup dataset is not bound to this source configuration")
    if old_cfg["pilot_sha256"] != binding["pilot_sha256"] or old_cfg["pilot_manifest_sha256"] != binding["pilot_manifest_sha256"]:
        raise ValueError("Lookup source dataset identity mismatch")
    audit_path = Path(binding["audit_report_path"])
    if auditor.sha256(audit_path) != binding["audit_report_sha256"]:
        raise ValueError("Source audit file changed since lookup construction")
    previous_audit = read_json(audit_path)
    if previous_audit["script_sha256"] != auditor.sha256(helper_dir / AUDITOR):
        raise ValueError("Audit helper changed since the original audit")
    for path, digest in previous_audit["source_sha256"].items():
        if auditor.sha256(path) != digest:
            raise ValueError("Source audit input changed: " + path)
    settings = verify_config_match(old_cfg, new_cfg)
    if set(old_cfg["models"]) != set(runner.MODEL_IDS):
        raise ValueError("Expected base plus all five adapter runs")
    print("Reproducing original historical-input scores ...", flush=True)
    old_audit = auditor.audit(source_run, helper_dir)
    print("Reproducing oracle-state lookup scores ...", flush=True)
    new_audit = auditor.audit(lookup_run, helper_dir)
    _, old_rows = runner.load_pilot(Path(old_cfg["pilot_dir"]), scorer)
    _, new_rows = runner.load_pilot(new_pilot, scorer)
    transformed = lookup_builder.validate_transformation(old_rows, new_rows, builder)
    models = {}
    for model in old_cfg["models"]:
        results = runner.load_completed(lookup_run / model, new_rows, new_saved["config_hash"], model)
        models[model] = compare_model(model, old_rows, new_rows, old_audit["models"][model],
                                     new_audit["models"][model], results, scorer, auditor)
    hashes = {**old_audit["source_sha256"], **new_audit["source_sha256"]}
    hashes[str(audit_path.resolve())] = binding["audit_report_sha256"]
    for name in (AUDITOR, RUNNER, SCORER, BUILDER, LOOKUP_BUILDER):
        hashes[str((helper_dir / name).resolve())] = auditor.sha256(helper_dir / name)
    for path, digest in hashes.items():
        if auditor.sha256(path) != digest:
            raise ValueError("Source changed while comparison was running: " + path)
    return {"status": "PASS_DESCRIPTIVE_PAIRED_COMPARISON", "script_sha256": auditor.sha256(__file__),
            "source_run": str(source_run), "lookup_run": str(lookup_run),
            "source_config_hash": old_saved["config_hash"], "lookup_config_hash": new_saved["config_hash"],
            "identity_check": settings, "transformation_check": transformed,
            "models": models, "source_sha256": hashes,
            "scope": ["All 96 paired cells retained per model; unscored outputs remain incorrect in accuracy denominators",
                      "24 source protocol clusters, not 96 independent protocols; different training runs reported separately",
                      "No inference, threshold fitting, bootstrap intervals, significance testing or head selection",
                      "Lookup changes explicit state availability AND history/input/output burden; not an isolated memory or length effect",
                      "Lookup D measures rule x explicit-state sensitivity; source D measures rule x history sensitivity",
                      "Exact-match/state-record targets differ across tasks; do not interpret lookup EM as repaired original-task EM",
                      "One-event correct empty prefixes do not measure historical state tracking; no lookup prefixOK statistic reported",
                      "Record error flags overlap; their sums are not numbers of unique errors",
                      "Source and every derivative remain exploratory pilot, not independent confirmation"]}


def summary_text(report):
    lines = ["=== E1 / E1b PAIRED COMPARISON ===",
             "All scores reproduced; all 96 source cells paired per model. CPU only.",
             "W2C=wrong/unscored -> correct; C2W=correct -> wrong/unscored.",
             "model SemV_history->lookup delta_pp W2C C2W lookup_FR lookup_FA"]
    for model, m in report["models"].items():
        s = m["summary"]; p = s["native_validity_paired"]; v = s["lookup_native"]
        lines.append(f"{model} {100*p['source_accuracy_all']:.2f}->{100*p['lookup_accuracy_all']:.2f} "
                     f"{p['delta_percentage_points']:+.2f} {p['wrong_to_correct']} {p['correct_to_wrong']} "
                     f"{v['false_rejections']}/{s['gold_valid_count']} {v['false_acceptances']}/{s['gold_invalid_count']}")
    lines += ["--- Diagnostic full-candidate vs Boolean-token checks ---",
              "model Q4_history->lookup Sep_history->lookup D_history->lookup lookup_boolD full/bool_sign_changes"]
    for model, m in report["models"].items():
        a, b = (m["summary"][k + "_diagnostic"] for k in ("source", "lookup"))
        bd = f"{b['boolean_D']:.3f}" if b["boolean_D"] is not None else "NA"
        lines.append(f"{model} {a['Q4_count']}->{b['Q4_count']}/24 {a['separable_quartets']}->{b['separable_quartets']}/24 "
                     f"{a['D']:.3f}->{b['D']:.3f} {bd} {b['full_boolean_sign_disagreements']}/{b['token_decomposition_count']}")
    lines += ["--- Stratified by SOURCE position; lookup itself always has one event ---",
              "model source_step SemV_history->lookup W2C C2W"]
    for model, m in report["models"].items():
        for pos, s in m["by_source_position_descriptive_only"].items():
            p = s["native_validity_paired"]
            lines.append(f"{model} {pos} {100*p['source_accuracy_all']:.2f}->{100*p['lookup_accuracy_all']:.2f} "
                         f"{p['wrong_to_correct']} {p['correct_to_wrong']}")
    lines += ["--- Lookup: correct validity but incorrect records ---"]
    for model, m in report["models"].items():
        e = m["summary"]["lookup_correct_validity_wrong_records"]
        lines.append(f"{model}: {e['count']}/96 (valid={e['on_gold_valid']}, invalid={e['on_gold_invalid']}); "
                     + json.dumps(e["overlapping_error_flags"], sort_keys=True))
    lines += ["Error flags may overlap. Full cases with raw outputs: lookup_error_cases.json.",
              "D_lookup is explicit-state lookup, NOT inferred-history sensitivity; pilot comparison, not a causal memory claim."]
    return "\n".join(lines) + "\n"


def self_test():
    p = paired_counts([(True, True), (False, True), (True, False), (False, False)])
    assert all(p[k] == 1 for k in ("both_correct", "wrong_to_correct", "correct_to_wrong", "both_wrong"))
    assert p["delta_percentage_points"] == 0 and p["count"] == 4
    valid = {"label": {"is_valid": True, "state_changes": [{"step": 1, "from": "S2", "to": "S3"}]}}
    invalid = {"label": {"is_valid": False, "state_changes": []}}
    assert record_error_flags(valid, valid["label"]["state_changes"]) == []
    assert record_error_flags(invalid, []) == []
    assert record_error_flags(valid, []) == ["missing_valid_transition"]
    assert record_error_flags(invalid, valid["label"]["state_changes"]) == ["records_emitted_for_invalid_first_event"]
    assert record_error_flags(valid, None) == ["records_unusable"]
    assert record_error_flags(valid, [{"step": 2, "from": "S0", "to": "S4"}]) == ["wrong_step_number", "wrong_from_state", "wrong_to_state"]
    assert record_error_flags(valid, valid["label"]["state_changes"] * 2) == ["extra_records_in_one_event_task"]
    try:
        paired_counts([(None, True)])
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown correctness must be explicitly mapped, not dropped")
    print("Paired-comparison self-tests: PASS (pair directions, failure denominator, empty prefixes and overlapping record flags)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookup-run", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return 0
    if args.lookup_run is None:
        parser.error("--lookup-run is required")
    run_dir = args.lookup_run.resolve()
    report = run_comparison(run_dir, Path(__file__).resolve().parent)
    out = Path(tempfile.mkdtemp(prefix="e1_lookup_comparison_", dir=str(run_dir.parent)))
    errors = [x for m in report["models"].values() for x in m["lookup_error_cases"]]
    for name, obj in (("report.json", report), ("lookup_error_cases.json", errors), ("source_sha256.json", report["source_sha256"])):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    text = summary_text(report) + "Saved: " + str(out) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, AssertionError, TypeError, ImportError) as exc:
        print(f"COMPARISON STOPPED: {type(exc).__name__}: {exc}\nOriginal experiment files were not modified.", file=sys.stderr)
        raise SystemExit(1)
