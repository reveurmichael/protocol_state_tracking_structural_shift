"""Independently rescore completed Llama 3.1 seed-46 test predictions.

Run from the repository root:
    python scripts/llama31_audit_rescore_tests.py

This uses only Python's standard library. It does not load a model or modify
the evaluation outputs. The audit is written to a new sibling directory.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DATA_ROOT = Path("datasets/protocol_state_tracking_v1/chat/compact_delta_conservative200_balanced_messages")
PRED_ROOT = Path("outputs/llama31/seed46_test_three_conditions_v1")
OUT = PRED_ROOT / "audit_rescore_v1"
SPLITS = ("test_id", "test_family_ood", "test_length_ood")
MODES = ("baseline", "guarded_loop_only", "guarded_loop_only_schema_v1")
STRICT_KEYS = {"is_valid", "state_changes", "first_invalid_step"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"JSONL row is not an object at {path}:{line_no}")
        rows.append(value)
    ids = [row.get("trace_id") for row in rows]
    if any(not isinstance(tid, str) or not tid for tid in ids):
        raise ValueError(f"missing trace_id in {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate trace_id in {path}")
    return rows


def normalize(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("result is not an object")
    position_keys = {"first_invalid_step", "first_invalid_event"} & set(value)
    if len(position_keys) != 1:
        raise ValueError("result must contain exactly one invalid-position key")
    key = next(iter(position_keys))
    if set(value) != {"is_valid", "state_changes", key}:
        raise ValueError("unexpected or missing result keys")
    position = value[key]
    if (type(value["is_valid"]) is not bool
            or not isinstance(value["state_changes"], list)
            or (position is not None and type(position) is not int)):
        raise ValueError("invalid result field types")
    return {"is_valid": value["is_valid"], "state_changes": value["state_changes"],
            "first_invalid_step": position}


def strict_schema(value: Any) -> bool:
    if (not isinstance(value, dict) or set(value) != STRICT_KEYS
            or type(value.get("is_valid")) is not bool
            or not isinstance(value.get("state_changes"), list)
            or (value.get("first_invalid_step") is not None
                and type(value.get("first_invalid_step")) is not int)):
        return False
    return all(isinstance(item, dict) and set(item) == {"step", "from", "to"}
               and type(item.get("step")) is int
               and isinstance(item.get("from"), str)
               and isinstance(item.get("to"), str)
               for item in value["state_changes"])


def task_and_label(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        raise ValueError(f"bad messages field: {row.get('trace_id')}")
    prompt = messages[-2].get("content", "")
    sections = re.search(r"(?ms)^PROTOCOL:\s*(.*?)^TRACE:\s*(.*?)^TASK:", prompt)
    if not sections:
        raise ValueError(f"cannot parse PROTOCOL/TRACE sections: {row['trace_id']}")
    protocol_text, trace_text = sections.groups()
    initial = re.search(r"(?m)^initial_state:\s*(\S+)\s*$", protocol_text)
    trace_initial = re.search(r"(?m)^initial_state:\s*(\S+)\s*$", trace_text)
    if not initial or not trace_initial or initial.group(1) != trace_initial.group(1):
        raise ValueError(f"missing or inconsistent initial_state: {row['trace_id']}")
    transition_rows = re.findall(
        r"(?m)^\s*(\S+)\s+\+\s+(\S+)\s+->\s+(\S+)\s*$", protocol_text
    )
    transitions = {(source, event): target for source, event, target in transition_rows}
    if len(transitions) != len(transition_rows):
        raise ValueError(f"duplicate protocol transition: {row['trace_id']}")
    event_section = re.search(r"(?ms)^events:\s*(.*)$", trace_text)
    events = re.findall(r"(?m)^\s*\d+\.\s*(\S+)\s*$", event_section.group(1)) if event_section else []
    if not transitions or not events:
        raise ValueError(f"missing transitions or events: {row['trace_id']}")
    label = normalize(json.loads(messages[-1]["content"]))
    task = {"initial_state": initial.group(1), "events": events, "transitions": transitions}
    return task, label


def replay(task: dict[str, Any]) -> dict[str, Any]:
    state, changes = task["initial_state"], []
    for step, event in enumerate(task["events"], 1):
        target = task["transitions"].get((state, event))
        if target is None:
            return {"is_valid": False, "state_changes": changes, "first_invalid_step": step}
        changes.append({"step": step, "from": state, "to": target})
        state = target
    return {"is_valid": True, "state_changes": changes, "first_invalid_step": None}


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prediction_checks(pred: dict[str, Any], task: dict[str, Any]) -> tuple[bool, bool]:
    """Return (shape_consistent, protocol_semantically_consistent)."""
    changes = pred["state_changes"]
    n, first_bad = len(task["events"]), pred["first_invalid_step"]
    if pred["is_valid"]:
        shape_ok = first_bad is None and len(changes) == n
        checked_steps = n
    else:
        shape_ok = (type(first_bad) is int and 1 <= first_bad <= n
                    and len(changes) == first_bad - 1)
        checked_steps = first_bad - 1 if type(first_bad) is int and 1 <= first_bad <= n else -1
    if not shape_ok:
        return False, False
    state = task["initial_state"]
    for step, item in enumerate(changes, 1):
        if (not isinstance(item, dict) or set(item) != {"step", "from", "to"}
                or type(item.get("step")) is not int or item["step"] != step
                or item.get("from") != state or not isinstance(item.get("to"), str)):
            return False, False
        event = task["events"][step - 1]
        target = task["transitions"].get((state, event))
        if target is None or item["to"] != target:
            return True, False
        state = target
    if pred["is_valid"]:
        return True, checked_steps == n
    bad_event = task["events"][first_bad - 1]
    return True, (task["transitions"].get((state, bad_event)) is None)


def decode_prediction(row: dict[str, Any]) -> tuple[dict[str, Any], bool, bool, bool]:
    raw = row.get("raw_prediction")
    if not isinstance(raw, str):
        return {}, False, False, False
    try:
        value = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (json.JSONDecodeError, ValueError):
        return {}, False, False, False
    alias = isinstance(value, dict) and "first_invalid_event" in value
    try:
        pred = normalize(value)
    except ValueError:
        return {}, True, False, alias
    return pred, True, strict_schema(value), alias


def rate(num: int, den: int) -> float:
    return num / den if den else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    valid = [row for row in rows if row["label"]["is_valid"]]
    invalid = [row for row in rows if not row["label"]["is_valid"]]
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row)
    return {
        "count": n,
        "valid_labels": len(valid),
        "invalid_labels": len(invalid),
        "json_syntax_valid_rate": rate(sum(row["json_syntax_valid"] for row in rows), n),
        "compatible_schema_valid_rate": rate(sum(row["compatible_schema_valid"] for row in rows), n),
        "strict_schema_valid_rate": rate(sum(row["strict_schema_valid"] for row in rows), n),
        "legacy_first_invalid_event_alias_count": sum(row["legacy_alias"] for row in rows),
        "validity_accuracy_all": rate(sum(row["compatible_schema_valid"] and row["prediction"]["is_valid"] == row["label"]["is_valid"] for row in rows), n),
        "exact_match_all": rate(sum(row["exact"] for row in rows), n),
        "trajectory_accuracy_all": rate(sum(row["trajectory_exact"] for row in rows), n),
        "pair_accuracy": rate(sum(len(group) == 2 and all(row["exact"] for row in group) for group in pairs.values()), len(pairs)),
        "pair_count": len(pairs),
        "false_rejections": sum(row["compatible_schema_valid"] and not row["prediction"]["is_valid"] for row in valid),
        "false_rejection_rate": rate(sum(row["compatible_schema_valid"] and not row["prediction"]["is_valid"] for row in valid), len(valid)),
        "false_accepts": sum(row["compatible_schema_valid"] and row["prediction"]["is_valid"] for row in invalid),
        "false_acceptance_rate": rate(sum(row["compatible_schema_valid"] and row["prediction"]["is_valid"] for row in invalid), len(invalid)),
        "shape_consistency_rate": rate(sum(row["shape_consistent"] for row in rows), n),
        "protocol_semantic_consistency_rate": rate(sum(row["protocol_consistent"] for row in rows), n),
        "stored_old_field_consistency_rate": rate(sum(row["stored_field_consistency"] is True for row in rows), sum(row["stored_field_consistency"] is not None for row in rows)),
        "stored_vs_shape_mismatches": sum(row["stored_field_consistency"] is not None and row["stored_field_consistency"] != row["shape_consistent"] for row in rows),
        "generation_cap_reached": sum(row["cap_reached"] for row in rows),
    }


def main() -> None:
    out_dir = OUT
    suffix = 2
    while out_dir.exists():
        out_dir = OUT.with_name(f"{OUT.name}_v{suffix}")
        suffix += 1
    all_data: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = {}
    hashes: dict[str, str] = {}
    for split in SPLITS:
        data_path = DATA_ROOT / f"{split}.jsonl"
        data_rows = read_jsonl(data_path)
        hashes[f"data/{split}"] = sha256(data_path)
        task_map, label_map = {}, {}
        for source_row in data_rows:
            tid = source_row["trace_id"]
            task, label = task_and_label(source_row)
            task_map[tid], label_map[tid] = task, label
        bad_gold = [tid for tid, task in task_map.items() if compact(replay(task)) != compact(label_map[tid])]
        if bad_gold:
            raise ValueError(f"gold labels fail protocol replay in {split}: {bad_gold[:5]}")
        all_data[split] = {tid: (task_map[tid], label_map[tid]) for tid in task_map}

    prediction_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for split in SPLITS:
        expected_ids = set(all_data[split])
        for mode in MODES:
            pred_path = PRED_ROOT / mode / f"{split}_predictions.jsonl"
            old_rows = read_jsonl(pred_path)
            hashes[f"predictions/{mode}/{split}"] = sha256(pred_path)
            if {row["trace_id"] for row in old_rows} != expected_ids:
                raise ValueError(f"prediction IDs do not match {split} data: {mode}")
            pair_kinds: dict[str, list[str]] = defaultdict(list)
            for old in old_rows:
                tid = old["trace_id"]
                pair_id, sep, kind = tid.rpartition("_")
                if not sep or kind not in {"valid", "invalid"}:
                    raise ValueError(f"ID does not end in _valid/_invalid: {tid}")
                pair_kinds[pair_id].append(kind)
                _, gold = all_data[split][tid]
                for field in ("label", "source_label"):
                    if field in old and compact(normalize(old[field])) != compact(gold):
                        raise ValueError(f"stored {field} differs from dataset label: {mode}/{split}/{tid}")
            broken = [pair for pair, kinds in pair_kinds.items()
                      if Counter(kinds) != Counter(("valid", "invalid"))]
            if broken:
                raise ValueError(f"incomplete or duplicate valid/invalid pairs in {mode}/{split}: {broken[:5]}")

            scored = []
            for old in old_rows:
                tid = old["trace_id"]
                task, label = all_data[split][tid]
                pred, json_ok, strict_ok, alias = decode_prediction(old)
                compatible_ok = json_ok and bool(pred)
                if compatible_ok:
                    shape_ok, protocol_ok = prediction_checks(pred, task)
                    exact = compact(pred) == compact(label)
                    trajectory_exact = compact(pred["state_changes"]) == compact(label["state_changes"])
                else:
                    shape_ok = protocol_ok = exact = trajectory_exact = False
                scored.append({
                    "trace_id": tid, "pair_id": tid.rpartition("_")[0], "label": label,
                    "prediction": pred, "json_syntax_valid": json_ok,
                    "compatible_schema_valid": compatible_ok, "strict_schema_valid": strict_ok,
                    "legacy_alias": alias, "exact": exact, "trajectory_exact": trajectory_exact,
                    "shape_consistent": shape_ok, "protocol_consistent": protocol_ok,
                    "stored_field_consistency": old.get("field_consistent") if type(old.get("field_consistent")) is bool else None,
                    "cap_reached": bool(old.get("cap_reached", False)),
                })
            prediction_rows[(split, mode)] = scored

    metrics: dict[str, Any] = {}
    baseline_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for split in SPLITS:
        baseline_maps[split] = {row["trace_id"]: row for row in prediction_rows[(split, "baseline")]}
        for mode in MODES:
            rows = prediction_rows[(split, mode)]
            result = summarize(rows)
            if mode != "baseline":
                switches = Counter()
                for row in rows:
                    old = baseline_maps[split][row["trace_id"]]
                    switches["fixed" if not old["exact"] and row["exact"] else
                             "regressed" if old["exact"] and not row["exact"] else
                             "both_correct" if old["exact"] else "both_wrong"] += 1
                result["exact_match_switches_vs_baseline"] = dict(switches)
            metrics[f"{mode}/{split}"] = result

    family_ids = set(all_data["test_family_ood"])
    length_ids = set(all_data["test_length_ood"])
    overlap = {"family_length_shared_trace_ids": len(family_ids & length_ids),
               "family_length_union_trace_ids": len(family_ids | length_ids)}
    out_dir.mkdir(parents=True)
    (out_dir / "metrics_independent.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "ood_split_overlap.json").write_text(json.dumps(overlap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for (split, mode), rows in prediction_rows.items():
        dest = out_dir / f"{mode}_{split}_audit_rows.jsonl"
        dest.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    metadata = {"data_root": str(DATA_ROOT), "prediction_root": str(PRED_ROOT), "output": str(out_dir),
                "splits": list(SPLITS), "modes": list(MODES), "sha256": hashes,
                "gold_labels_protocol_replay_verified": True,
                "schema_note": "Compatible parsing accepts first_invalid_event as a legacy alias; strict schema requires first_invalid_step."}
    (out_dir / "run_meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Independent audit complete")
    print(f"{'condition/split':43} {'N':>5} {'strict':>8} {'exact':>8} {'pair':>8} {'protocol':>10} {'FR':>5} {'FA':>5} {'cap':>5}")
    for key, result in metrics.items():
        print(f"{key:43} {result['count']:5d} "
              f"{result['strict_schema_valid_rate']:8.3f} "
              f"{result['exact_match_all']:8.3f} "
              f"{result['pair_accuracy']:8.3f} "
              f"{result['protocol_semantic_consistency_rate']:10.3f} "
              f"{result['false_rejections']:5d} {result['false_accepts']:5d} "
              f"{result['generation_cap_reached']:5d}")
    print(f"OOD overlap: {overlap}")
    print(f"Detailed files: {out_dir}")


if __name__ == "__main__":
    main()
