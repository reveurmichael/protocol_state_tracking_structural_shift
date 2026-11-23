"""Summarize error components in Llama seed-46 family-OOD audit rows.

Offline and read-only for model outputs. Run from the repository root:
    python scripts/llama31_diagnose_ood_errors.py
This is retrospective test analysis, not a tuning/evaluation loop.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


PRED_ROOT = Path("outputs/llama31/seed46_test_three_conditions_v1")
AUDIT_ROOT = PRED_ROOT / "audit_rescore_v1"
DATA_ROOT = Path("datasets/protocol_state_tracking_v1/chat/compact_delta_conservative200_balanced_messages")
SPLIT = "test_family_ood"
MODES = ("baseline", "guarded_loop_only", "guarded_loop_only_schema_v1")


def load_rows(path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        tid = row.get("trace_id")
        if not isinstance(tid, str) or tid in result:
            raise ValueError(f"missing/duplicate trace_id at {path}:{line_no}")
        result[tid] = row
    return result


def component(row: dict[str, Any]) -> dict[str, Any]:
    pred, gold = row.get("prediction", {}), row["label"]
    parsed = bool(row.get("compatible_schema_valid"))
    validity_wrong = parsed and pred.get("is_valid") != gold.get("is_valid")
    trajectory_wrong = not bool(row.get("trajectory_exact"))
    position_wrong = parsed and pred.get("first_invalid_step") != gold.get("first_invalid_step")
    if not parsed:
        kind = "unparsed_or_incompatible_schema"
    elif not validity_wrong and not trajectory_wrong and position_wrong:
        kind = "first_invalid_position_only"
    elif validity_wrong and not trajectory_wrong:
        kind = "validity_only"
    elif not validity_wrong and trajectory_wrong:
        kind = "trajectory_only"
    elif validity_wrong and trajectory_wrong:
        kind = "validity_and_trajectory"
    elif row.get("exact"):
        kind = "exact"
    else:
        kind = "other"
    return {"kind": kind, "validity_wrong": validity_wrong,
            "trajectory_wrong": trajectory_wrong, "position_wrong": position_wrong,
            "protocol_consistent": bool(row.get("protocol_consistent")),
            "strict_schema_valid": bool(row.get("strict_schema_valid")),
            "exact": bool(row.get("exact"))}


def main() -> None:
    modes = {mode: load_rows(AUDIT_ROOT / f"{mode}_{SPLIT}_audit_rows.jsonl") for mode in MODES}
    id_sets = [set(rows) for rows in modes.values()]
    if any(ids != id_sets[0] for ids in id_sets[1:]):
        raise ValueError("condition trace_id sets differ")
    ids = id_sets[0]
    length_ids = {row["trace_id"] for row in load_jsonl(DATA_ROOT / "test_length_ood.jsonl")}

    aggregate, by_validity = {}, {}
    per_id = {}
    for mode, rows in modes.items():
        component_rows = {tid: component(row) for tid, row in rows.items()}
        per_id[mode] = component_rows
        aggregate[mode] = {
            "count": len(rows),
            "exact": sum(x["exact"] for x in component_rows.values()),
            "strict_schema_failures": sum(not x["strict_schema_valid"] for x in component_rows.values()),
            "validity_wrong": sum(x["validity_wrong"] for x in component_rows.values()),
            "trajectory_wrong": sum(x["trajectory_wrong"] for x in component_rows.values()),
            "first_invalid_position_wrong": sum(x["position_wrong"] for x in component_rows.values()),
            "protocol_inconsistent": sum(not x["protocol_consistent"] for x in component_rows.values()),
            "error_component_partition": dict(Counter(x["kind"] for x in component_rows.values())),
        }
        pair = Counter()
        for tid, row in rows.items():
            gold = row["label"]["is_valid"]
            if row.get("compatible_schema_valid"):
                pred_valid = row["prediction"].get("is_valid")
                pred_class = "valid" if pred_valid is True else "invalid" if pred_valid is False else "bad_value"
            else:
                pred_class = "unparsed"
            pair[f"gold_{'valid' if gold else 'invalid'}_pred_{pred_class}"] += 1
        by_validity[mode] = dict(pair)

    switches = Counter()
    regression_components = Counter()
    fixed_components = Counter()
    schema_disagreements = []
    changed_cases = []
    for tid in sorted(ids):
        base, guarded, schema = (modes[mode][tid] for mode in MODES)
        same = base["exact"], guarded["exact"]
        category = "fixed" if not same[0] and same[1] else "regressed" if same[0] and not same[1] else "both_correct" if same[0] else "both_wrong"
        switches[category] += 1
        if guarded.get("prediction") != schema.get("prediction"):
            schema_disagreements.append(tid)
        if category in {"fixed", "regressed"}:
            guarded_component = component(guarded)
            if category == "regressed":
                regression_components[guarded_component["kind"]] += 1
            else:
                fixed_components[component(base)["kind"]] += 1
            changed_cases.append({"trace_id": tid, "pair_id": tid.rpartition("_")[0],
                "also_in_test_length_ood": tid in length_ids, "switch": category,
                "gold": base["label"],
                "baseline": {"prediction": base.get("prediction"), **component(base)},
                "guarded": {"prediction": guarded.get("prediction"), **guarded_component}})

    if switches["fixed"] != 4 or switches["regressed"] != 63:
        raise ValueError(f"switch counts differ from prior audit: {dict(switches)}")
    out = PRED_ROOT / "error_diagnosis_v1"
    suffix = 2
    while out.exists():
        out = PRED_ROOT / f"error_diagnosis_v1_{suffix}"
        suffix += 1
    out.mkdir(parents=True)
    (out / "switch_cases.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in changed_cases) + "\n", encoding="utf-8")
    summary = {
        "split": SPLIT,
        "family_length_overlap": {"family_trace_ids": len(ids), "length_trace_ids": len(length_ids), "shared_trace_ids": len(ids & length_ids)},
        "switches_baseline_vs_guarded": dict(switches),
        "per_condition": aggregate,
        "validity_confusion_counts": by_validity,
        "guarded_regression_error_components": dict(regression_components),
        "baseline_error_components_among_guarded_fixes": dict(fixed_components),
        "guarded_vs_schema_v1_prediction_disagreements": len(schema_disagreements),
        "schema_disagreement_trace_ids": schema_disagreements,
        "switch_cases_file": str(out / "switch_cases.jsonl"),
        "note": "Retrospective TEST analysis only; use dev or untouched validation for any intervention.",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    main()
