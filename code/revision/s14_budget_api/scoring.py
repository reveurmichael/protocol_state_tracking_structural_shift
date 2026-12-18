"""Frozen scoring functions extracted without changes from the archived scorer.
See data provenance for source hashes. No GPU dependencies.
"""
import json
from collections import Counter
TOP_KEYS = {"is_valid", "state_changes", "first_invalid_step"}
CHANGE_KEYS = {"step", "from", "to"}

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

def semantic_fields(row, raw, scorer):
    """Predeclared compatibility scoring, separate from strict native schema.

    Validity: is_valid/valid booleans, conflicting aliases are unscorable.
    Records: state_changes, else trajectory/state_trajectory including initial
    state and every event. No sorting, clipping, inferring first-invalid-step,
    reconstruction from current_state, or repairing missing state transitions.
    """
    syntax, pred, duplicate_keys, _ = scorer.strict_load(raw)
    if not syntax or not isinstance(pred, dict) or duplicate_keys:
        pred = {}
    validity_keys = [k for k in ("is_valid", "valid") if k in pred]
    guess = None
    ambiguous_validity = False
    if validity_keys:
        vals = [pred[k] for k in validity_keys]
        if all(type(x) is bool for x in vals) and len(set(vals)) == 1:
            guess = vals[0]
        else:
            ambiguous_validity = True
    records, source = None, "missing"
    if "state_changes" in pred:
        if scorer.records_typed(pred["state_changes"]):
            records, source = pred["state_changes"], "state_changes"
        else:
            source = "malformed_state_changes"
    else:
        keys = [k for k in ("trajectory", "state_trajectory") if k in pred]
        if keys:
            vals = [pred[k] for k in keys]
            valid_lists = all(isinstance(v, list) and len(v) >= 1 and
                              all(isinstance(s, str) and bool(s) for s in v) for v in vals)
            if valid_lists and all(v == vals[0] for v in vals) and vals[0][0] == row["protocol"]["initial_state"]:
                trajectory = vals[0]
                records = [{"step": i, "from": trajectory[i-1], "to": trajectory[i]} for i in range(1, len(trajectory))]
                source = "+".join(keys)
            else:
                source = "unusable_or_conflicting_trajectory"
    gold = row["label"]
    validity_ok = guess is not None and guess == gold["is_valid"]
    records_ok = records is not None and records == gold["state_changes"]
    return {"prediction_is_valid": guess, "validity_correct": validity_ok,
            "records_correct": records_ok, "joint_correct": validity_ok and records_ok,
            "validity_unscored": guess is None, "ambiguous_validity_aliases": ambiguous_validity,
            "records_unusable": records is None, "record_source": source,
            "false_rejection": gold["is_valid"] and guess is False,
            "false_acceptance": not gold["is_valid"] and guess is True}
