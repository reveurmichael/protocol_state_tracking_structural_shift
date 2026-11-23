"""Export Llama seed-46 family-OOD cases for retrospective error analysis.

Offline only: reads the frozen data, predictions and independent audit; writes
a separate case bundle. Run from the repository root:
    python scripts/llama31_export_ood_error_cases.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llama31_audit_rescore_tests import compact, read_jsonl


DATA_ROOT = Path("datasets/protocol_state_tracking_v1/chat/compact_delta_conservative200_balanced_messages")
PRED_ROOT = Path("outputs/llama31/seed46_test_three_conditions_v1")
AUDIT_ROOT = PRED_ROOT / "audit_rescore_v1"
SPLIT = "test_family_ood"
MODES = ("baseline", "guarded_loop_only", "guarded_loop_only_schema_v1")


def first_difference(pred: Any, gold: dict[str, Any]) -> int | None:
    if not isinstance(pred, dict):
        return 1
    a, b = pred.get("state_changes"), gold.get("state_changes")
    if not isinstance(a, list) or not isinstance(b, list):
        return 1
    for index, (left, right) in enumerate(zip(a, b), 1):
        if compact(left) != compact(right):
            return index
    if len(a) != len(b):
        return min(len(a), len(b)) + 1
    if pred.get("is_valid") != gold.get("is_valid"):
        return 0
    if pred.get("first_invalid_step") != gold.get("first_invalid_step"):
        return min(len(a), len(b)) + 1
    return None


def main() -> None:
    data = read_jsonl(DATA_ROOT / f"{SPLIT}.jsonl")
    task_by_id = {row["trace_id"]: row["messages"][-2]["content"] for row in data}
    length_ids = {row["trace_id"] for row in read_jsonl(DATA_ROOT / "test_length_ood.jsonl")}
    audit_by_mode, raw_by_mode = {}, {}
    for mode in MODES:
        audit_rows = read_jsonl(AUDIT_ROOT / f"{mode}_{SPLIT}_audit_rows.jsonl")
        raw_rows = read_jsonl(PRED_ROOT / mode / f"{SPLIT}_predictions.jsonl")
        audit_map = {row["trace_id"]: row for row in audit_rows}
        raw_map = {row["trace_id"]: row for row in raw_rows}
        if set(audit_map) != set(task_by_id) or set(raw_map) != set(task_by_id):
            raise ValueError(f"trace IDs do not match data for {mode}")
        audit_by_mode[mode], raw_by_mode[mode] = audit_map, raw_map

    kinds = {"fixed": 0, "regressed": 0, "both_correct": 0, "both_wrong": 0}
    error_counts = {}
    candidates = {"fixed": [], "regressed": [], "both_wrong": []}
    schema_disagreements = []
    for tid, task_prompt in task_by_id.items():
        rows = {mode: audit_by_mode[mode][tid] for mode in MODES}
        gold = rows["baseline"]["label"]
        if any(compact(rows[mode]["label"]) != compact(gold) for mode in MODES):
            raise ValueError(f"audit labels differ across conditions for {tid}")
        for mode, row in rows.items():
            if row["exact"]:
                continue
            pred_valid = row.get("prediction", {}).get("is_valid") if row.get("compatible_schema_valid") else None
            label_valid = gold["is_valid"]
            kind = "false_rejection" if label_valid and pred_valid is False else (
                "false_accept" if not label_valid and pred_valid is True else "other_or_unparsed")
            counts = error_counts.setdefault(mode, {"exact": 0, "trajectory_exact": 0,
                "protocol_consistent": 0, "strict_schema_valid": 0,
                "false_rejection": 0, "false_accept": 0, "other_or_unparsed": 0})
            counts[kind] += 1
        for mode, row in rows.items():
            counts = error_counts.setdefault(mode, {"exact": 0, "trajectory_exact": 0,
                "protocol_consistent": 0, "strict_schema_valid": 0,
                "false_rejection": 0, "false_accept": 0, "other_or_unparsed": 0})
            counts["exact"] += bool(row["exact"])
            counts["trajectory_exact"] += bool(row["trajectory_exact"])
            counts["protocol_consistent"] += bool(row["protocol_consistent"])
            counts["strict_schema_valid"] += bool(row["strict_schema_valid"])

        base_ok, guarded_ok = rows["baseline"]["exact"], rows["guarded_loop_only"]["exact"]
        category = ("fixed" if not base_ok and guarded_ok else "regressed" if base_ok and not guarded_ok
                    else "both_correct" if base_ok else "both_wrong")
        kinds[category] += 1
        guard_pred = rows["guarded_loop_only"].get("prediction")
        schema_pred = rows["guarded_loop_only_schema_v1"].get("prediction")
        schema_same = compact(guard_pred) == compact(schema_pred)
        if not schema_same:
            schema_disagreements.append(tid)

        if category in {"fixed", "regressed", "both_wrong"}:
            record = {
                "trace_id": tid,
                "pair_id": tid.rpartition("_")[0],
                "category": category,
                "also_in_test_length_ood": tid in length_ids,
                "task_prompt": task_prompt,
                "gold": gold,
                "conditions": {},
            }
            for mode, row in rows.items():
                record["conditions"][mode] = {
                    "prediction": row.get("prediction"),
                    "raw_prediction": raw_by_mode[mode][tid].get("raw_prediction", ""),
                    "exact": bool(row["exact"]),
                    "trajectory_exact": bool(row["trajectory_exact"]),
                    "protocol_consistent": bool(row["protocol_consistent"]),
                    "strict_schema_valid": bool(row["strict_schema_valid"]),
                    "cap_reached": bool(row["cap_reached"]),
                    "first_difference_step": first_difference(row.get("prediction"), gold),
                }
            record["guarded_schema_canonical_prediction_equal"] = schema_same
            if category in {"fixed", "regressed"}:
                candidates[category].append(record)
            else:
                candidates["both_wrong"].append(record)

    # Deterministic, label-stratified sample: up to 10 valid and 10 invalid labels.
    both_wrong_sample = []
    for label_valid in (True, False):
        pool = sorted((item for item in candidates["both_wrong"]
                       if item["gold"]["is_valid"] is label_valid), key=lambda x: x["trace_id"])
        take = min(10, len(pool))
        if take:
            indices = [round(i * (len(pool) - 1) / (take - 1)) for i in range(take)] if take > 1 else [len(pool) // 2]
            both_wrong_sample.extend(pool[index] for index in indices)
    # The disagreement list is reported in full; retain any such cases for inspection too.
    selected = candidates["fixed"] + candidates["regressed"] + both_wrong_sample
    selected_ids = {item["trace_id"] for item in selected}
    for tid in schema_disagreements:
        if tid not in selected_ids:
            row = audit_by_mode["baseline"][tid]
            selected.append({"trace_id": tid, "pair_id": tid.rpartition("_")[0],
                "category": "schema_condition_disagreement",
                "also_in_test_length_ood": tid in length_ids,
                "task_prompt": task_by_id[tid], "gold": row["label"],
                "conditions": {mode: {"prediction": audit_by_mode[mode][tid].get("prediction"),
                    "raw_prediction": raw_by_mode[mode][tid].get("raw_prediction", ""),
                    "exact": bool(audit_by_mode[mode][tid]["exact"]),
                    "trajectory_exact": bool(audit_by_mode[mode][tid]["trajectory_exact"]),
                    "protocol_consistent": bool(audit_by_mode[mode][tid]["protocol_consistent"]),
                    "strict_schema_valid": bool(audit_by_mode[mode][tid]["strict_schema_valid"]),
                    "cap_reached": bool(audit_by_mode[mode][tid]["cap_reached"]),
                    "first_difference_step": first_difference(audit_by_mode[mode][tid].get("prediction"), row["label"])}
                    for mode in MODES}, "guarded_schema_canonical_prediction_equal": False})

    out = PRED_ROOT / "ood_error_cases_v1"
    suffix = 2
    while out.exists():
        out = PRED_ROOT / f"ood_error_cases_v1_{suffix}"
        suffix += 1
    out.mkdir(parents=True)
    cases_path = out / "family_ood_cases.jsonl"
    cases_path.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in selected) + "\n", encoding="utf-8")
    summary: dict[str, Any] = {
        "split": SPLIT,
        "baseline_vs_guarded_exact_switches": kinds,
        "per_condition_error_counts": error_counts,
        "guarded_vs_schema_v1_canonical_prediction_disagreements": len(schema_disagreements),
        "schema_disagreement_trace_ids": schema_disagreements,
        "common_wrong_manual_sample_count": len(both_wrong_sample),
        "exported_case_count": len(selected),
        "length_ood_trace_overlap": sum(tid in length_ids for tid in task_by_id),
        "length_ood_total_trace_ids": len(length_ids),
        "cases_file": str(cases_path),
        "note": "Retrospective test-set error analysis only; do not tune and re-report on these same test cases.",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
