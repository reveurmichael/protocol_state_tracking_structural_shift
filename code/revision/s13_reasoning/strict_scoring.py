"""Exact scoring functions extracted from the frozen audit; see provenance.json."""
import json
TOP_KEYS={"is_valid","state_changes","first_invalid_step"}
CHANGE_KEYS={"step","from","to"}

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
