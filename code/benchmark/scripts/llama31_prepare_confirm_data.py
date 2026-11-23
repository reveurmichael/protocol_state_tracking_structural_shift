"""Prepare and independently replay-audit a confirm dataset for Llama evaluation.

This is CPU-only. It joins the confirm runner inputs with raw protocols/traces
and gold labels, verifies the execution labels and valid/invalid pairs, then
writes the input schema expected by llama31_confirm_eval.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Non-object JSONL row in {path}")
    return rows


def index(rows: list[dict[str, Any]], key: str, source: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Missing {key} in {source}")
        if value in result:
            raise ValueError(f"Duplicate {key}={value} in {source}")
        result[value] = row
    return result


def canonical_label(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Gold label must be an object")
    position_keys = {"first_invalid_step", "first_invalid_event"} & set(value)
    if len(position_keys) != 1 or set(value) != {"is_valid", "state_changes", *position_keys}:
        raise ValueError("Gold label has missing/unexpected fields")
    position = value[next(iter(position_keys))]
    if (type(value["is_valid"]) is not bool or not isinstance(value["state_changes"], list)
            or (position is not None and type(position) is not int)):
        raise ValueError("Gold label has invalid field types")
    return {"is_valid": value["is_valid"], "state_changes": value["state_changes"],
            "first_invalid_step": position}


def replay(protocol: dict[str, Any], events: list[str]) -> tuple[dict[str, Any], list[str]]:
    transitions = protocol.get("transitions")
    if not isinstance(transitions, list) or not transitions:
        raise ValueError("Protocol has no transitions")
    mapping = {}
    for transition in transitions:
        key = (transition["source"], transition["event"])
        if key in mapping:
            raise ValueError(f"Nondeterministic protocol transition: {key}")
        mapping[key] = transition["target"]
    state = protocol["initial_state"]
    states = [state]
    changes = []
    for step, event in enumerate(events, 1):
        target = mapping.get((state, event))
        if target is None:
            return {"is_valid": False, "state_changes": changes,
                    "first_invalid_step": step}, states
        changes.append({"step": step, "from": state, "to": target})
        state = target
        states.append(state)
    return {"is_valid": True, "state_changes": changes, "first_invalid_step": None}, states


def build(confirm_dir: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError(f"Refusing to overwrite existing output: {output_dir}")
    paths = {
        "protocols": confirm_dir / "raw/protocols.jsonl",
        "traces": confirm_dir / "raw/traces.jsonl",
        "runner": confirm_dir / "eval/runner.jsonl",
        "gold": confirm_dir / "eval/gold.jsonl",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required sources: " + ", ".join(missing))

    protocols = index(read_jsonl(paths["protocols"]), "protocol_id", paths["protocols"])
    traces = index(read_jsonl(paths["traces"]), "trace_id", paths["traces"])
    runners = index(read_jsonl(paths["runner"]), "trace_id", paths["runner"])
    gold = index(read_jsonl(paths["gold"]), "trace_id", paths["gold"])
    if set(runners) != set(traces) or set(gold) != set(traces):
        raise ValueError("runner/gold/raw trace_id sets do not match exactly")

    output_rows = []
    pair_members: dict[str, list[dict[str, Any]]] = {}
    for trace_id, trace in traces.items():
        protocol_id = trace.get("protocol_id")
        if protocol_id not in protocols:
            raise ValueError(f"Unknown protocol_id for {trace_id}: {protocol_id}")
        protocol = protocols[protocol_id]
        runner, gold_row = runners[trace_id], gold[trace_id]
        if runner.get("protocol_id") != protocol_id or gold_row.get("protocol_id") != protocol_id:
            raise ValueError(f"protocol_id disagreement for {trace_id}")
        prompt = runner.get("input")
        events = trace.get("events")
        if not isinstance(prompt, str) or "PROTOCOL:" not in prompt or "TRACE:" not in prompt:
            raise ValueError(f"Missing rendered protocol/trace input for {trace_id}")
        if not isinstance(events, list) or not events or not all(isinstance(x, str) for x in events):
            raise ValueError(f"Invalid events for {trace_id}")
        if runner.get("stratum") != gold_row.get("stratum"):
            raise ValueError(f"stratum disagreement for {trace_id}")

        expected, states = replay(protocol, events)
        label = canonical_label(gold_row.get("label"))
        if label != expected:
            raise ValueError(f"Gold disagrees with independent replay for {trace_id}")
        if trace.get("is_valid") is not expected["is_valid"]:
            raise ValueError(f"Raw validity disagrees with replay for {trace_id}")
        if trace.get("first_invalid_step") != expected["first_invalid_step"]:
            raise ValueError(f"Raw invalid position disagrees with replay for {trace_id}")
        if trace.get("states") != states:
            raise ValueError(f"Raw states disagree with replay for {trace_id}")

        suffix = "_valid" if expected["is_valid"] else "_invalid"
        if not trace_id.endswith(suffix):
            raise ValueError(f"trace_id suffix disagrees with label: {trace_id}")
        pair_id = trace_id[:-len(suffix)]
        partner_id = trace.get("paired_trace_id")
        if not isinstance(partner_id, str) or not partner_id:
            raise ValueError(f"Missing paired_trace_id for {trace_id}")
        pair_members.setdefault(pair_id, []).append({"trace": trace, "label": label,
                                                     "partner_id": partner_id, "events": events})
        output_rows.append({"trace_id": trace_id, "pair_id": pair_id,
                            "protocol_id": protocol_id, "stratum": runner.get("stratum"),
                            "user_prompt": prompt, "protocol": protocol,
                            "events": events, "label": label})

    for pair_id, members in pair_members.items():
        if len(members) != 2:
            raise ValueError(f"Pair {pair_id} has {len(members)} rows, expected 2")
        left, right = members
        if (left["partner_id"] != right["trace"]["trace_id"]
                or right["partner_id"] != left["trace"]["trace_id"]):
            raise ValueError(f"Pair references are not reciprocal: {pair_id}")
        if left["label"]["is_valid"] == right["label"]["is_valid"]:
            raise ValueError(f"Pair is not one valid and one invalid: {pair_id}")
        if left["events"] != right["events"]:
            if len(left["events"]) != len(right["events"]):
                raise ValueError(f"Pair event lengths differ: {pair_id}")
            differing = [i for i, (a, b) in enumerate(zip(left["events"], right["events"])) if a != b]
            if len(differing) != 1:
                raise ValueError(f"Pair does not differ at exactly one event: {pair_id}")

    output_dir.mkdir(parents=True)
    output_path = output_dir / "confirm_eval.jsonl"
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows),
                           encoding="utf-8")
    manifest = {
        "source_dir": str(confirm_dir.resolve()),
        "source_files": {str(path.resolve()): sha256(path) for path in paths.values()},
        "output_file": output_path.name,
        "output_sha256": sha256(output_path),
        "count": len(output_rows),
        "protocol_count": len(protocols),
        "pair_count": len(pair_members),
        "valid_count": sum(row["label"]["is_valid"] for row in output_rows),
        "invalid_count": sum(not row["label"]["is_valid"] for row in output_rows),
        "independent_replay_passed": True,
        "pair_checks_passed": True,
        "note": "This checks data consistency, not that the set is untouched or structurally OOD.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.confirm_dir, args.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
