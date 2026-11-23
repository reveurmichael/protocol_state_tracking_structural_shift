"""Independently rescore the Llama 3.1 seed-46 schema smoke predictions.

This is an offline audit: it does not load a model and never edits input files.
Run from the repository root with:
    python scripts/llama31_audit_rescore.py
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DATA = Path("datasets/protocol_state_tracking_v1/chat/compact_delta_conservative200_balanced_messages/dev.jsonl")
PRED_ROOT = Path("outputs/llama31/schema_smoke_seed46_v2")
OUT = PRED_ROOT / "audit_rescore_v1"
MODES = ("baseline", "guarded_loop_only", "guarded_loop_only_schema_v1")
EXPECTED_KEYS = {"is_valid", "state_changes", "first_invalid_step"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    ids = [r.get("trace_id") for r in rows]
    if any(not x for x in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"missing or duplicate trace_id in {path}")
    return rows


def task_from_row(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    messages = row["messages"]
    text = messages[-2]["content"]
    match = re.search(r"(?ms)^PROTOCOL:\s*(.*?)^TRACE:\s*(.*?)^TASK:", text)
    if not match:
        raise ValueError(f"cannot find PROTOCOL/TRACE/TASK sections: {row['trace_id']}")
    protocol_text, trace_text = match.groups()
    initial = re.search(r"(?m)^initial_state:\s*(\S+)\s*$", protocol_text)
    trace_initial = re.search(r"(?m)^initial_state:\s*(\S+)\s*$", trace_text)
    if not initial or not trace_initial or initial.group(1) != trace_initial.group(1):
        raise ValueError(f"missing or inconsistent initial_state: {row['trace_id']}")
    transitions = re.findall(
        r"(?m)^\s*(\S+)\s+\+\s+(\S+)\s+->\s+(\S+)\s*$", protocol_text
    )
    events_block = re.search(r"(?ms)^events:\s*(.*)$", trace_text)
    events = re.findall(r"(?m)^\s*\d+\.\s*(\S+)\s*$", events_block.group(1)) if events_block else []
    if not transitions or not events:
        raise ValueError(f"no transitions or numbered events: {row['trace_id']}")
    task = {
        "initial_state": initial.group(1),
        "events": events,
        "transitions": {(src, event): dst for src, event, dst in transitions},
    }
    label = json.loads(messages[-1]["content"])
    return task, normalize(label)


def normalize(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("result is not a JSON object")
    pos_keys = {"first_invalid_step", "first_invalid_event"} & set(value)
    if len(pos_keys) != 1:
        raise ValueError("result must have exactly one invalid-position field")
    pos_key = next(iter(pos_keys))
    if set(value) != {"is_valid", "state_changes", pos_key}:
        raise ValueError("unexpected or missing result keys")
    pos = value[pos_key]
    if (type(value["is_valid"]) is not bool or not isinstance(value["state_changes"], list)
            or (pos is not None and type(pos) is not int)):
        raise ValueError("invalid result field types")
    return {"is_valid": value["is_valid"], "state_changes": value["state_changes"],
            "first_invalid_step": pos}


def strict_schema(value: Any) -> bool:
    return (isinstance(value, dict) and set(value) == EXPECTED_KEYS
            and type(value.get("is_valid")) is bool
            and isinstance(value.get("state_changes"), list)
            and (value.get("first_invalid_step") is None
                 or type(value.get("first_invalid_step")) is int))


def replay(task: dict[str, Any]) -> dict[str, Any]:
    state, changes = task["initial_state"], []
    for step, event in enumerate(task["events"], 1):
        target = task["transitions"].get((state, event))
        if target is None:
            return {"is_valid": False, "state_changes": changes, "first_invalid_step": step}
        changes.append({"step": step, "from": state, "to": target})
        state = target
    return {"is_valid": True, "state_changes": changes, "first_invalid_step": None}


def structurally_consistent(pred: dict[str, Any], task: dict[str, Any]) -> bool:
    n, k = len(task["events"]), pred["first_invalid_step"]
    changes = pred["state_changes"]
    if pred["is_valid"]:
        if k is not None or len(changes) != n:
            return False
    elif type(k) is not int or not 1 <= k <= n or len(changes) != k - 1:
        return False
    previous = task["initial_state"]
    for step, item in enumerate(changes, 1):
        if (not isinstance(item, dict) or set(item) != {"step", "from", "to"}
                or type(item.get("step")) is not int or item.get("step") != step
                or item.get("from") != previous or not isinstance(item.get("to"), str)):
            return False
        previous = item["to"]
    return True


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def parse_prediction(row: dict[str, Any]) -> tuple[dict[str, Any], bool, bool, bool, bool]:
    raw = row.get("raw_prediction")
    if not isinstance(raw, str):
        return {}, False, False, False, False
    try:
        value = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (json.JSONDecodeError, ValueError):
        return {}, False, False, False, False
    alias_used = isinstance(value, dict) and "first_invalid_event" in value
    try:
        pred = normalize(value)
    except ValueError:
        return {}, True, False, strict_schema(value), alias_used
    return pred, True, True, strict_schema(value), alias_used


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        raise ValueError("no aligned predictions")
    valid = [r for r in rows if r["label"]["is_valid"]]
    invalid = [r for r in rows if not r["label"]["is_valid"]]
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        pairs[r["pair_id"]].append(r)
    return {
        "count": n,
        "json_syntax_valid_rate": sum(r["json_syntax_valid"] for r in rows) / n,
        "compatible_schema_valid_rate": sum(r["parse_success"] for r in rows) / n,
        "strict_schema_valid_rate": sum(r["strict_schema_valid"] for r in rows) / n,
        "legacy_first_invalid_event_alias_count": sum(r["legacy_alias_used"] for r in rows),
        "validity_accuracy_all": sum(r["parse_success"] and r["prediction"]["is_valid"] == r["label"]["is_valid"] for r in rows) / n,
        "exact_match_all": sum(r["exact"] for r in rows) / n,
        "trajectory_accuracy_all": sum(r["trajectory_exact"] for r in rows) / n,
        "pair_accuracy": sum(len(g) == 2 and all(r["exact"] for r in g) for g in pairs.values()) / len(pairs),
        "pair_count": len(pairs),
        "false_rejections": sum(r["parse_success"] and not r["prediction"]["is_valid"] for r in valid),
        "false_rejection_rate": ratio(sum(r["parse_success"] and not r["prediction"]["is_valid"] for r in valid), len(valid)),
        "false_accepts": sum(r["parse_success"] and r["prediction"]["is_valid"] for r in invalid),
        "false_acceptance_rate": ratio(sum(r["parse_success"] and r["prediction"]["is_valid"] for r in invalid), len(invalid)),
        "structural_consistency_rate": sum(r["structural_consistent"] for r in rows) / n,
        "protocol_replay_exact_rate": sum(r["protocol_replay_exact"] for r in rows) / n,
        "generation_cap_reached": sum(r["cap_reached"] for r in rows),
        "stored_field_consistency_mismatches": sum(r["stored_field_consistency"] != r["structural_consistent"] for r in rows if r["stored_field_consistency"] is not None),
    }


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"output already exists; choose a new OUT path: {OUT}")
    data_rows = load_jsonl(DATA)
    tasks, labels = {}, {}
    for row in data_rows:
        tasks[row["trace_id"]], labels[row["trace_id"]] = task_from_row(row)
    data_pairs: dict[str, set[str]] = defaultdict(set)
    for tid, label in labels.items():
        pair, sep, kind = tid.rpartition("_")
        if not sep or kind not in {"valid", "invalid"}:
            raise ValueError(f"trace_id does not end in _valid/_invalid: {tid}")
        data_pairs[pair].add(kind)
    incomplete_data_pairs = [p for p, kinds in data_pairs.items() if kinds != {"valid", "invalid"}]
    if incomplete_data_pairs:
        raise ValueError(f"dataset has incomplete valid/invalid pairs: {incomplete_data_pairs[:5]}")
    label_mismatches = [tid for tid, task in tasks.items() if dump(replay(task)) != dump(labels[tid])]
    if label_mismatches:
        raise ValueError(f"dataset label disagrees with protocol replay on {len(label_mismatches)} rows; examples={label_mismatches[:5]}")

    data_ids = set(tasks)
    scored: dict[str, list[dict[str, Any]]] = {}
    input_hashes = {"dataset": digest(DATA)}
    for mode in MODES:
        source = PRED_ROOT / mode / "dev_predictions.jsonl"
        source_rows = load_jsonl(source)
        input_hashes[mode] = digest(source)
        if {r["trace_id"] for r in source_rows} != data_ids:
            raise ValueError(f"trace_id mismatch for {mode}")
        pred_pairs: dict[str, list[str]] = defaultdict(list)
        for old in source_rows:
            tid = old["trace_id"]
            pair, _, kind = tid.rpartition("_")
            pred_pairs[pair].append(kind)
            for stored_key in ("label", "source_label"):
                if stored_key in old and dump(normalize(old[stored_key])) != dump(labels[tid]):
                    raise ValueError(f"stored {stored_key} does not match dataset label: {mode}/{tid}")
        malformed_pairs = [p for p, kinds in pred_pairs.items()
                           if Counter(kinds) != Counter(("valid", "invalid"))]
        if malformed_pairs:
            raise ValueError(f"prediction pair is incomplete or duplicated for {mode}: {malformed_pairs[:5]}")
        scored[mode] = []
        for old in source_rows:
            tid = old["trace_id"]
            pred, syntax, compatible, strict, alias_used = parse_prediction(old)
            pair_id = tid.rpartition("_")[0]
            label = labels[tid]
            row = {
                "trace_id": tid, "pair_id": pair_id, "label": label,
                "prediction": pred, "json_syntax_valid": syntax,
                "parse_success": compatible, "strict_schema_valid": strict,
                "legacy_alias_used": alias_used,
                "exact": compatible and dump(pred) == dump(label),
                "trajectory_exact": compatible and dump(pred["state_changes"]) == dump(label["state_changes"]),
                "structural_consistent": compatible and structurally_consistent(pred, tasks[tid]),
                "protocol_replay_exact": compatible and dump(pred) == dump(replay(tasks[tid])),
                "stored_field_consistency": old.get("field_consistent") if type(old.get("field_consistent")) is bool else None,
                "cap_reached": bool(old.get("cap_reached", False)),
            }
            scored[mode].append(row)

    summary = {mode: metrics(rows) for mode, rows in scored.items()}
    baseline = {r["trace_id"]: r for r in scored["baseline"]}
    for mode in MODES[1:]:
        switches = Counter()
        for r in scored[mode]:
            old = baseline[r["trace_id"]]
            switches["fixed" if not old["exact"] and r["exact"] else
                     "regressed" if old["exact"] and not r["exact"] else
                     "both_correct" if old["exact"] else "both_wrong"] += 1
        summary[mode]["exact_match_switches_vs_baseline"] = dict(switches)

    OUT.mkdir(parents=True)
    (OUT / "metrics_independent.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for mode, rows in scored.items():
        (OUT / f"{mode}_audit_rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    meta = {"data": str(DATA), "prediction_root": str(PRED_ROOT), "output": str(OUT),
            "input_sha256": input_hashes, "count": len(data_rows),
            "dataset_label_replay_mismatches": len(label_mismatches), "modes": list(MODES),
            "note": "Compatible schema accepts the legacy first_invalid_event alias; strict schema requires first_invalid_step."}
    (OUT / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote independent audit to: {OUT}")


if __name__ == "__main__":
    main()
