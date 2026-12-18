"""Unchanged semantic_fields function from the frozen pilot source."""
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
