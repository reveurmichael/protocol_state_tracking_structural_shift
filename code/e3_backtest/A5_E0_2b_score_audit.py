"""Independent CPU-only audit of existing Qwen compact_delta predictions.

No model loading or modification of historical scores. All new artifacts go
into a unique e0_2b_* directory. Use --self-test to test the scorer without data.
Schema types, internal consistency, and reference correctness are distinct.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import tempfile
import traceback


TOP_KEYS = {"is_valid", "state_changes", "first_invalid_step"}
CHANGE_KEYS = {"step", "from", "to"}
SPLITS = ("test_id", "test_family_ood", "test_length_ood")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def strict_load(raw):
    duplicates = []
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                duplicates.append(key)
            obj[key] = value
        return obj
    def reject_constant(value):
        raise ValueError("Non-JSON numeric constant: " + value)
    try:
        if not isinstance(raw, str):
            raise TypeError("raw_prediction must be text")
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=reject_constant)
        return True, value, duplicates, None
    except (ValueError, TypeError, RecursionError) as exc:
        return False, None, [], f"{type(exc).__name__}: {exc}"


def positive_int(value):
    return type(value) is int and value >= 1


def records_typed(value):
    return isinstance(value, list) and all(
        isinstance(x, dict) and set(x) == CHANGE_KEYS and positive_int(x.get("step"))
        and isinstance(x.get("from"), str) and bool(x["from"])
        and isinstance(x.get("to"), str) and bool(x["to"])
        for x in value
    )


def typed_schema(pred):
    return (isinstance(pred, dict) and set(pred) == TOP_KEYS
            and type(pred.get("is_valid")) is bool
            and records_typed(pred.get("state_changes"))
            and (pred.get("first_invalid_step") is None
                 or positive_int(pred.get("first_invalid_step"))))


def consistency_errors(pred):
    if not typed_schema(pred):
        return ["typed_schema_invalid"]
    changes = pred["state_changes"]
    errors = []
    if [x["step"] for x in changes] != list(range(1, len(changes) + 1)):
        errors.append("nonconsecutive_or_reordered_steps")
    if any(a["to"] != b["from"] for a, b in zip(changes, changes[1:])):
        errors.append("state_chain_discontinuous")
    k = pred["first_invalid_step"]
    if pred["is_valid"]:
        if k is not None:
            errors.append("valid_but_reports_invalid_step")
    elif not positive_int(k) or k != len(changes) + 1:
        errors.append("invalid_step_not_after_recorded_valid_prefix")
    return errors


def score_one(gold, raw):
    syntax, value, duplicates, error = strict_load(raw)
    # Duplicate keys are syntactically parseable, but ambiguous: no field credit.
    usable = syntax and isinstance(value, dict) and not duplicates
    pred = value if usable else {}
    schema = usable and typed_schema(pred)
    consistency = consistency_errors(pred) if schema else ["typed_schema_invalid"]
    judgment = pred.get("is_valid") if type(pred.get("is_valid")) is bool else None
    rec_ok = records_typed(pred.get("state_changes")) and pred["state_changes"] == gold["state_changes"]
    validity_ok = judgment is not None and judgment == gold["is_valid"]
    invalid_step_ok = (not gold["is_valid"] and positive_int(pred.get("first_invalid_step"))
                       and pred["first_invalid_step"] == gold["first_invalid_step"])
    complete = bool(schema and not consistency and pred == gold)
    return {
        "json_syntax_valid": syntax,
        "duplicate_json_keys": duplicates,
        "typed_schema_valid": bool(schema),
        "internally_consistent": bool(schema and not consistency),
        "consistency_errors": consistency,
        "prediction_is_valid": judgment,
        "validity_correct": validity_ok,
        "records_correct": rec_ok,
        "invalid_step_correct": invalid_step_ok,
        "complete_correct": complete,
        "false_rejection": gold["is_valid"] and judgment is False,
        "false_acceptance": not gold["is_valid"] and judgment is True,
        "unscored_validity": judgment is None,
        "correct_records_wrong_judgment": rec_ok and judgment is not None and not validity_ok,
        "correct_records_missing_judgment": rec_ok and judgment is None,
        "parse_error": error,
    }


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def aggregate(golds, scored, pairs):
    n = len(golds)
    nv = sum(g["is_valid"] for g in golds.values())
    ni = n - nv
    c = Counter()
    for tid, r in scored.items():
        for key in ("json_syntax_valid", "typed_schema_valid", "internally_consistent",
                    "validity_correct", "records_correct", "invalid_step_correct",
                    "complete_correct", "false_rejection", "false_acceptance",
                    "correct_records_wrong_judgment", "correct_records_missing_judgment"):
            c[key] += int(r[key])
        c["unscored_valid" if golds[tid]["is_valid"] else "unscored_invalid"] += int(r["unscored_validity"])
    pair_ok = sum(all(scored[tid]["complete_correct"] for tid in ids) for ids in pairs.values())
    return {"count": n, "gold_valid_count": nv, "gold_invalid_count": ni,
            "pair_count": len(pairs), "counts": dict(c),
            "json_syntax_rate": rate(c["json_syntax_valid"], n),
            "typed_schema_rate": rate(c["typed_schema_valid"], n),
            "internal_consistency_rate": rate(c["internally_consistent"], n),
            "validity_accuracy_all": rate(c["validity_correct"], n),
            "state_record_accuracy_all": rate(c["records_correct"], n),
            "invalid_step_accuracy_all_invalid": rate(c["invalid_step_correct"], ni),
            "complete_output_accuracy_all": rate(c["complete_correct"], n),
            "pair_complete_accuracy": rate(pair_ok, len(pairs)),
            "false_rejection_rate": rate(c["false_rejection"], nv),
            "false_acceptance_rate": rate(c["false_acceptance"], ni),
            "record_judgment_disagreement_rate_all": rate(c["correct_records_wrong_judgment"], n)}


def self_test():
    valid = {"is_valid": True, "state_changes": [{"step": 1, "from": "S0", "to": "S1"}], "first_invalid_step": None}
    invalid = {"is_valid": False, "state_changes": [], "first_invalid_step": 1}
    cases = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        cases.append(name)
    golds = {"a_valid": valid, "a_invalid": invalid, "b_valid": valid, "b_invalid": invalid}
    raws = {"a_valid": json.dumps(valid), "a_invalid": json.dumps(invalid), "b_valid": "[]", "b_invalid": "not JSON"}
    scores = {k: score_one(golds[k], v) for k, v in raws.items()}
    metrics = aggregate(golds, scores, {"a": ["a_valid", "a_invalid"], "b": ["b_valid", "b_invalid"]})
    check("failed_rows_remain_in_denominators", all(metrics[k] == 0.5 for k in (
        "validity_accuracy_all", "complete_output_accuracy_all", "invalid_step_accuracy_all_invalid", "pair_complete_accuracy")))
    check("syntax_is_distinct_from_schema", metrics["json_syntax_rate"] == 0.75 and metrics["typed_schema_rate"] == 0.5)
    bad = json.loads(json.dumps(valid)); bad["state_changes"][0]["step"] = True
    check("boolean_is_not_integer_step", not score_one(valid, json.dumps(bad))["typed_schema_valid"])
    bad = json.loads(json.dumps(valid)); del bad["state_changes"][0]["from"]
    check("missing_nested_key_rejected", not score_one(valid, json.dumps(bad))["typed_schema_valid"])
    bad = dict(invalid); bad["first_invalid_step"] = "1"
    check("string_invalid_step_rejected", not score_one(invalid, json.dumps(bad))["typed_schema_valid"])
    bad = dict(valid); bad["first_invalid_step"] = 2
    r = score_one(valid, json.dumps(bad))
    check("type_valid_does_not_mean_consistent", r["typed_schema_valid"] and not r["internally_consistent"] and not r["complete_correct"])
    bad = dict(valid); bad["is_valid"] = False; bad["first_invalid_step"] = 2
    r = score_one(valid, json.dumps(bad))
    check("correct_records_wrong_decision_retained", r["records_correct"] and r["false_rejection"] and r["correct_records_wrong_judgment"] and not r["complete_correct"])
    check("invalid_first_event_empty_prefix", score_one(invalid, json.dumps(invalid))["complete_correct"])
    loop = {"is_valid": True, "state_changes": [{"step": 1, "from": "S0", "to": "S0"}], "first_invalid_step": None}
    check("self_loops_are_records", score_one(loop, json.dumps(loop))["complete_correct"])
    raw = '{"is_valid":true,"is_valid":false,"state_changes":[],"first_invalid_step":1}'
    r = score_one(invalid, raw)
    check("duplicate_keys_ambiguous", r["json_syntax_valid"] and r["duplicate_json_keys"] and r["unscored_validity"] and not r["complete_correct"])
    check("nonfinite_constant_not_json", not score_one(valid, '{"is_valid": NaN}')["json_syntax_valid"])
    check("missing_prediction_counts_as_failure", score_one(valid, None)["unscored_validity"] and not score_one(valid, None)["complete_correct"])
    bad = {"is_valid": True, "state_changes": [
        {"step": 2, "from": "S1", "to": "S2"}, {"step": 1, "from": "S0", "to": "S1"}], "first_invalid_step": None}
    check("do_not_sort_to_repair_records", not score_one(valid, json.dumps(bad))["internally_consistent"])
    return {"passed": len(cases), "total": len(cases), "cases": cases, "fixture_metrics": metrics}


def jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("row is not an object")
                yield line_number, obj
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc


def load_reference(path):
    expected, golds, pairs = {}, {}, defaultdict(list)
    for line, row in jsonl(path):
        tid = row.get("trace_id")
        if not isinstance(tid, str) or not tid or tid in expected:
            raise ValueError(f"Reference duplicate or missing trace_id at line {line}")
        messages = row.get("messages", [])
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError(f"Reference missing final assistant answer: {tid}")
        syntax, label, duplicates, _ = strict_load(messages[-1].get("content"))
        if not syntax or duplicates or not typed_schema(label) or consistency_errors(label):
            raise ValueError(f"Reference contract violation: {tid}")
        expected[tid], golds[tid] = row, label
        pair_id = row.get("pair_id")
        if not pair_id:
            match = re.fullmatch(r"(.+)_(valid|invalid)", tid)
            if not match or (match.group(2) == "valid") != label["is_valid"]:
                raise ValueError(f"Cannot certify legacy pair grouping: {tid}")
            pair_id = match.group(1)
        pairs[str(pair_id)].append(tid)
    if not expected:
        raise ValueError("Empty reference dataset")
    for pid, ids in pairs.items():
        if len(ids) != 2 or {golds[t]["is_valid"] for t in ids} != {True, False}:
            raise ValueError(f"Pair is not exactly one valid and one invalid reference: {pid}")
        if len({expected[t].get("protocol_id") for t in ids}) != 1:
            raise ValueError(f"Pair mixes protocols: {pid}")
    return expected, golds, dict(pairs)


def canonical(obj):
    # Preserves distinctions such as true vs 1 that Python equality would lose.
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def audit_file(pred_path, reference, detail_path):
    expected, golds, pairs = reference
    predictions = {}
    for line, row in jsonl(pred_path):
        tid = row.get("trace_id")
        if not isinstance(tid, str) or tid in predictions:
            raise ValueError(f"Missing/duplicate prediction trace_id at line {line}")
        if tid not in expected:
            raise ValueError(f"Prediction trace_id not in reference: {tid}")
        if "label" not in row or canonical(row["label"]) != canonical(golds[tid]):
            raise ValueError(f"Embedded prediction label differs from reference: {tid}")
        if row.get("protocol_id") != expected[tid].get("protocol_id"):
            raise ValueError(f"Protocol identity differs from reference: {tid}")
        predictions[tid] = row
    missing = sorted(set(expected) - set(predictions))
    scored = {}
    with detail_path.open("w", encoding="utf-8") as f:
        for tid, label in golds.items():
            row = predictions.get(tid, {})
            raw = row.get("raw_prediction")
            r = score_one(label, raw)
            scored[tid] = r
            item = {"trace_id": tid, "protocol_id": expected[tid].get("protocol_id"),
                    "prediction_row_present": tid in predictions, "label": label,
                    "raw_prediction": raw, **r}
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    metrics = aggregate(golds, scored, pairs)
    return {"status": "COMPLETE" if not missing else "INCOMPLETE_COVERAGE",
            "reference_count": len(expected), "prediction_rows": len(predictions),
            "missing_predictions": missing, "missing_raw_prediction_count": sum(
                not isinstance(r.get("raw_prediction"), str) for r in predictions.values()),
            "prediction_path": str(pred_path), "prediction_sha256": sha256(pred_path),
            "metrics": metrics, "details": str(detail_path)}


def pct(value):
    return "N/A" if value is None else f"{100 * value:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-parent", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(42, 47), default=list(range(42, 47)))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    tests = self_test()
    print(f"Scorer self-tests: {tests['passed']}/{tests['total']}", flush=True)
    if args.self_test:
        print(json.dumps(tests["fixture_metrics"], indent=2))
        return
    if not args.root.is_dir():
        print("ERROR: Project directory missing:", args.root)
        return
    data_root = args.data_root or args.root / "datasets/protocol_state_tracking_v1/chat/compact_delta"
    parent = args.output_parent or args.root / "outputs/a5_mechanistic"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="e0_2b_", dir=str(parent)))
    report = {"stage": "E0.2b", "script_sha256": sha256(__file__), "self_tests": tests,
              "references": {}, "runs": [],
              "policy": {
                  "raw_source": "raw_prediction only; never infer missing fields from gold or stored prediction",
                  "denominators": "all reference inputs; first-error uses all reference-invalid inputs; FR/FA use respective reference classes",
                  "schema": "exact keys and nested field types, positive integer steps excluding booleans",
                  "consistency": "consecutive ordered records, state continuity, validity and first-error/prefix consistency",
                  "field_scores": "independent exact field matches; other malformed fields need not erase an otherwise readable correct field",
                  "complete_output": "typed schema, internal consistency, all fields equal reference",
                  "syntax": "strict JSON constants; duplicate keys are syntax-parseable but ambiguous and earn no field credit",
                  "missing_rows": "count as failures against reference denominator and flag incomplete coverage",
                  "pair_grouping": "explicit pair_id or validated legacy valid/invalid suffix, exactly two opposite-label entries per same protocol",
                  "scope": "existing five Qwen adapter runs only; no base semantic remapping, no model inference, no dataset semantic re-execution",
                  "overlap": "Family and Length are separate reports; do not add overlapping splits",
                  "old_metrics": "displayed for comparison, never overwritten",
              }}
    references = {}
    for split in SPLITS:
        path = data_root / f"{split}.jsonl"
        try:
            references[split] = load_reference(path)
            report["references"][split] = {"path": str(path), "sha256": sha256(path),
                                           "count": len(references[split][0]), "pairs": len(references[split][2])}
        except Exception as exc:
            report["references"][split] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    summary = ["=== E0.2b SUMMARY ===", f"self_tests: {tests['passed']}/{tests['total']}",
               "Rates in %. J=JSON syntax; S=typed schema; C=internal consistency; V=validity; EM=complete output."]
    for seed in args.seeds:
        tag = "20261027_v1" if seed <= 44 else "20261028_v1"
        folder = args.root / "outputs" / f"qwen3_compact_seed{seed}_maxnew256_full_{tag}"
        for split in SPLITS:
            entry = {"seed": seed, "split": split}
            try:
                if split not in references:
                    raise ValueError(report["references"][split]["error"])
                pred = folder / f"{split}_predictions.jsonl"
                entry.update(audit_file(pred, references[split], out / f"seed{seed}_{split}_audit.jsonl"))
                for name in ("run.json", "metrics.json"):
                    path = folder / name
                    if path.is_file():
                        entry[name] = {"sha256": sha256(path), "content": json.loads(path.read_text(encoding="utf-8"))}
                m = entry["metrics"]
                c = m["counts"]
                line = (f"seed{seed} {split}: J={pct(m['json_syntax_rate'])} S={pct(m['typed_schema_rate'])} "
                        f"C={pct(m['internal_consistency_rate'])} V={pct(m['validity_accuracy_all'])} EM={pct(m['complete_output_accuracy_all'])} "
                        f"FR={c.get('false_rejection', 0)}/{m['gold_valid_count']} FA={c.get('false_acceptance', 0)}/{m['gold_invalid_count']} "
                        f"missing={len(entry['missing_predictions'])}")
                summary.append(line)
                print(line, flush=True)
            except Exception as exc:
                entry.update({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
                summary.append(f"seed{seed} {split}: ERROR {entry['error']}")
                print(summary[-1], flush=True)
            report["runs"].append(entry)
            (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    complete = sum(r.get("status") == "COMPLETE" for r in report["runs"])
    report["audit_status"] = "COMPLETE" if complete == len(args.seeds) * len(SPLITS) else "NEEDS_REVIEW"
    summary.append(f"Completed files: {complete}/{len(args.seeds) * len(SPLITS)}")
    summary.append("Family and Length overlap: do not sum their counts.")
    summary.append("Saved: " + str(out / "report.json"))
    summary.append("Model inference, base-weight content hashing and hook verification remain pending.")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    text = "\n".join(summary) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
